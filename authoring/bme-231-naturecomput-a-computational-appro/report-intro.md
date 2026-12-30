# Role A engineering report

## Decision and task boundary

The repository passed the fit gate. Its neuronal transfer and adaptation operators run in array batches on ARM64 with no trained checkpoint, nonfree runtime, remote data or human recordings. I used the authorized computational biology base image with gpus = 0 and no Compose override. The seed's GPU preference was unnecessary for the measured workload. The container starts as root. Only the verifier's isolated Python worker runs with reduced privileges. No prior B or C reports existed when authoring began.

Each batch represents 216 virtual subjects, 68 cortical regions, 44,064 isolated sweeps and 3,525,120 connected region-steps in two arms. The unknowns are four spatial fields of excitatory and inhibitory synaptic decay, spike-triggered adaptation and background input. The target of the second stage is the response to a new sequence of focal stimuli on the actual 68-region structural network. The paper supplies the forward model and perturbation setting. Spatial inversion, acquisition errors and paired scoring are new benchmark work. These are in-silico response measurements without a clinical interpretation.

## Grounding and execution

See PROVENANCE.md for the exact section and source map. The local transfer operator includes the original excitatory and inhibitory conductances, voltage moments, correlation time, fitted threshold polynomial and firing rate. The local update preserves inhibitory feedback, adaptation and the additional drive shared by both populations. Cortical propagation uses the repository's weights and tract lengths. Verification uses a separate frozen extraction for simulation and sums over lag groups. The reference solver gathers individual delayed samples, with the same history boundary. The grader checks the prefix, imports only the two submitted modules, observes column calls in both phases and compares all six state traces per region against an independent replay using the actual fitted parameters. Estimated parameters and outputs cross the process boundary as fixed-size float64 data. Truth stays in the grading process.

A separate source audit in crosscheck.py exercised the upstream numerical methods and the vendored step at 4,096 sampled operating points. Componentwise maximum absolute differences were 3.56e-15 Hz, 7.11e-15 Hz and zero pA or smaller. The replay audit on 12 more virtual subjects found maximum error 7.43e-13. One extra delay tick, transposing the weight matrix, and zeroing all tracts each violated the physical check in all 12 regimes. See crosscheck.log.

The public contract defines frame endpoints, prehistory, array orientation, rectification, measurement noise and missingness, units, simultaneous updates, spatial statistics, elementwise tolerances and inclusive thresholds. There is no random choice or tie breaking at scoring time. The public smoke exercises only the array interface.

## Inversion and controls

The reference fits standardized latent physiological fields and sweep-specific offsets and slopes. It transforms to the independent detector noise coordinates, models missing samples explicitly and evaluates all four finite-difference sensitivities by broadcasting full recurrent trajectories. A robust damped fit initializes each region. Increasing the spatial precision then couples all regional normal equations. Eliminating the local variables leaves a 24-dimensional system per subject, so the algorithm preserves cross-parameter uncertainty and stays within memory. The reference estimates no fields from hidden targets. Its batch size of 24 is a memory choice independent of the 18-subject conditions.

* nop leaves the workspace untouched.
* standalone_bypass installs the working estimator and replay in a separate module. It passes a separate smoke check but leaves the required hooks empty.
* decoupled_or_static uses the supplied biological centres everywhere and performs a full connected replay.
* local_robust solves the entire nonlinear calibration problem separately in each region. It includes whitening, missing frames, robust reweighting, offset and slope nuisance terms, marginal priors and region-specific damping with step acceptance.
* strong_competent_baseline additionally recomputes the local curvature, removes marginal prior precision and performs heteroscedastic Gaussian spatial shrinkage in the supplied basis with a separate regional residual. It uses both levels of the generative model and a complete physical replay. The two-stage approximation loses joint uncertainty between parameters and cannot revise local nonlinear trajectories during the spatial fit.

All five controls live under a-controls. The empirical separation is evidence against these algorithms. A frontier-agent trial was outside this authoring run.

## Stress design and calibration

Each row of the private generator varies decay balance, input, adaptation and recording quality. Short calibration pulses of varying onset and width, correlated fluctuations, missing blocks, channel mixing, baseline drift, independent artifacts and two temporally distinct stimulation sites or groups make the protocols nonstationary. The rows use 18 independent fields and recording realizations each. The setup spans weak and strong adaptation, shortened excitation, prolonged inhibition, mixed changes, low and high drive, velocity variation and different coupling gains. Inhibitory centres are bounded below by excitatory centre plus 1.30 ms to avoid the sustained saturated states observed in early simulation trials.

`final.sh` reproduces the final Docker trials after building the supplied environment with the prescribed dev tag. All trials used --rm, two CPUs, the four thread variables set to 2, no network and 2,850 MiB memory. The verifier and smoke ran in the same CPU image. Each invocation began from a clean workspace. Private logs in final-logs record the verification output, reward and cgroup peak in bytes.

The solver was frozen before validation. Pilot sweeps determined pooled limits. Earlier stress runs on seeds 49621873 and 88675123 led to two condition-limit adjustments. Adaptation tightened from 0.169 to 0.162 and tonic changed from 0.097 to 0.0985. The independent seeds 7239982, 825994 and 390866 were unused until after those changes. See stress-plan.md for the reason for extending the sample after the first blind batch. Only SEED changes for the independent suite. The same source, model, bounds and reward logic apply to both.
