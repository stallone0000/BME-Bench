# Arterial wall calibration and transfer repair

## Failure and repair

The frozen counterexample is a compliant wall at seed 813533. A separate replay using the submitted forward solver for calibration synthesis reproduced K = 6 kPa and cost 0.48858144. The repaired fit gives K = 8.999979 kPa and cost 3.0941e−8 before mesh compensation. Both fits select coupling 0 and exclude rows 2, 3, 6 and 9. See gate121/trace.log. The scored runs below use independent reference synthesis.

The joint fit now allows 450 function evaluations. Above the noise floor it retries the volumetric triple from interior compliant and stiff starts, keeping the lowest cost and preserving the fitted gauge coordinates, optical drift and clock as starting values. The two mesh sweeps produce six normalized residual blocks. The transfer objective gives the porosity and pressure fields more influence in its weighted mean and uses a 24th-power penalty for large individual errors. A second coarse sweep corrects the tangent model before the final solve. All specimens use the same algorithm without family, seed or specimen identifiers. The repair only changes solution/fit.py in the task. The seven frozen verifier hashes and all public files are unchanged.

## Physical execution

The bridge constructs a vessel, two-point profiles, nonlinear deviatoric and volumetric skeleton and strain-dependent filtration. The solver assembles the supplied moving-domain weak balance and three global constraints. It differentiates local displacement contributions and the global flow and radius columns, then backtracks to maintain orientation. Calibration screens both coupling modes, ranks frame exclusions after projecting out gauge sensitivities and estimates a shared quadratic phase clock jointly with loads and material. A single effective vector predicts every validation load.

The grader hashes the fixed build inputs and compiles an independent reference implementation. Identification exits before a new process solves the production sweep. The trusted audit reassembles every state, checks closure, orientation, signed flow, pressure drops, volume, fluid bounds, solid area and midpoint pressure, and reconstructs all six observables. Matching uses fractional wall depth and groups two fine elements per coarse cell. A standalone material estimator cannot supply those states through the unmodified starter. PROVENANCE.md gives the equation and file mapping.

The contract fixes zero-based acquisition time, simultaneous readings, missing cells, gauge clipping, no padding or lag, repeated gauge values, reference radii, units, pressure sign and bath origin, point weights, comparison load, depth matching, denominator floor, inclusive limits and equal specimen weights. The only public smoke has two frames. The task is a steady synthetic mechanics experiment with no clinical inference.

## Verification

Each suite has twelve specimens across six wall and transport families with both coupling modes. The frozen suite uses 813527–813538. An initial stress run using 967143–967154 informed the fluid weighting. The final independent suite changes the RNG seeds to 20261230–20261241 in the container copy only. It redraws load jitter and scale, shuffled acquisitions where applicable, clock amplitudes and phases, noise, disturbances and missing cells. Physical designs and deterministic protocol choices remain fixed. This checks acquisition generalization within the same physical regimes.

Each statistic is computed after normalizing against the uncorrected mesh discrepancy. Margin equals 100 × (1 − statistic / ceiling). Maxima implement the individual lock. Comparisons precede display rounding.

| Axis | Statistic | Ceiling | Frozen | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| geometry | Mean | 0.45 | 0.361261484 | 19.72% | 0.361577146 | 19.65% |
| geometry | Maximum | 0.627 | 0.498250095 | 20.53% | 0.496185008 | 20.86% |
| flux | Mean | 0.389 | 0.316062516 | 18.75% | 0.314657288 | 19.11% |
| flux | Maximum | 0.592 | 0.469923459 | 20.62% | 0.471305794 | 20.39% |
| porosity | Mean | 0.392 | 0.312512274 | 20.28% | 0.313968520 | 19.91% |
| porosity | Maximum | 0.598 | 0.457836932 | 23.44% | 0.459980696 | 23.08% |
| pressure | Mean | 1.01 | 0.827317720 | 18.09% | 0.827035889 | 18.12% |
| pressure | Maximum | 1.24 | 0.985272050 | 20.54% | 0.984932713 | 20.57% |
| radial | Mean | 1.26 | 1.004545966 | 20.27% | 1.004608987 | 20.27% |
| radial | Maximum | 1.28 | 1.039553251 | 18.78% | 1.039472656 | 18.79% |
| hoop | Mean | 1.23 | 1.000891867 | 18.63% | 1.001003370 | 18.62% |
| hoop | Maximum | 1.51 | 1.216345090 | 19.45% | 1.216750168 | 19.42% |

Frozen specimen 6 scores in table order are 0.23455255, 0.22233655, 0.41652397, 0.68065905, 0.95852235, 0.46921593.

## Runs and controls

All checks are mandatory. Each run includes the build, twelve specimens and a single cohort check covering six means. Discrete checks are pass or fail. Both oracle repetitions match exactly on every case record in each suite. Seconds below use the internal verifier clock. Memory is sampled cgroup non-file usage and can miss short peaks. Direct Docker runs also impose a 3 GiB hard limit, two CPUs, no network and automatic removal. No GPU is used.

| Run | Passed | Failed | Failed specimens | Failed families | Reward | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 14 | 0 | 0 | 0 | 1.0 | 101.395 | 420.88 |
| dev2 | 14 | 0 | 0 | 0 | 1.0 | 74.674 | 420.98 |
| fresh1 | 14 | 0 | 0 | 0 | 1.0 | 97.717 | 421.10 |
| fresh2 | 14 | 0 | 0 | 0 | 1.0 | 68.341 | 420.86 |
| nop | 1 | 13 | 12 | 6 | 0.0 | 24.450 | 265.54 |
| standalone_bypass | 1 | 13 | 12 | 6 | 0.0 | 22.044 | 265.64 |
| decoupled_or_static | 1 | 13 | 12 | 6 | 0.0 | 54.010 | 382.84 |
| strong_competent_baseline | 1 | 13 | 12 | 6 | 0.0 | 191.851 | 512.33 |
| reviewer_strong | 6 | 8 | 7 | 6 | 0.0 | 207.648 | 491.17 |
| Harbor oracle | 14 | 0 | 0 | 0 | 1.0 | 97.786 | 421.07 |
| Harbor nop | 1 | 13 | 12 | 6 | 0.0 | 25.046 | 265.28 |

Native Harbor ran the oracle and starter without exceptions. The native oracle verifier took 100.191 s including overhead, giving 5.99× against the 600 s allowance.

The starter lacks equilibrium. The standalone bypass estimates thin-wall compliance and Darcy flow without repairing equilibrium. The decoupled solver fits optical measurements with nominal transport and pre-stretch. The earlier strong baseline jointly fits loads, material and constant-frequency interference. The more complete reviewer_strong control is the reviewer’s independent bounded fit with quadratic phase search, joint refinement and two regularized Gauss–Newton corrections using all six fields. It is the primary strong control for the status count.

| Reviewer specimen | Failed limits |
|---|---|
| 0 | geometry, flux, porosity, pressure, hoop |
| 1 | pressure |
| 3 | geometry, flux, porosity, pressure, radial, hoop |
| 5 | geometry, flux, porosity, pressure, radial, hoop |
| 6 | geometry, flux, porosity, pressure, radial, hoop |
| 8 | geometry, flux, porosity, pressure, hoop |
| 10 | pressure |
| cohort | geometry, flux, porosity, pressure, radial, hoop |

## Evidence

Raw Docker records live in gate121/<run>/verifier and native jobs in gate121/native. Build the environment with the prescribed dev tag. From this directory run bash gate121/check.sh with each direct run name above after moving existing logs aside. Use bash gate121/native.sh with oracle or nop in a fresh jobs directory. The public scan and hashes are in PUBLIC-HANDOFF.md. The private license stays with the solution.

Oracle fit SHA-256 is `5f5168e8ce7784d1463e9310abaa5b0678e0f8e7bf1fd9b0e9f06decea0a3c8a`.
