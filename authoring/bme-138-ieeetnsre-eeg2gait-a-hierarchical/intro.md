# Round zero verification

## Scope and upstream path

This is a session-calibrated inverse problem for actual walking in a controlled simulator. There is no patient or motor-imagery inference claim. See PROVENANCE.md for source links, bibliographic discrepancies, line ranges and the boundary between the published model and the new engineering extension. No earlier review reports existed at intake.

The pinned code supplies the temporal convolution, geometry-derived adjacency normalization, two graph branches, residual fusion, grouped spatial projection, and the combined loss. The extraction script vendor.py reads the symlinked sources and emits both cleaned modules to an empty DEST directory. The model reduces 25 filters to 12, freezes the impulse responses, uses a second anisotropic adjacency and a calibrated spatial readout, and preserves the sample clock. This makes session inversion tractable without training or GPU allocations. A split verifier imports only protected code into the scoring process. The two submissions are method bodies in those modules. First the estimator returns motor coordinates and motion. The trusted graph processes the reconstructed nominal field. The decoder in a separate process sees the resulting tokens and session calibration. The trusted loss runs on ordered time-last trajectories. Files added beside the starter never enter that path. This enforces the interface for ordinary submissions. Both processes share a root container, which limits isolation against malicious agents.

## Phantom and reference

Each suite has 12 regimes and four independent 11 s bouts per regime. Each bout has a 59-electrode cap on a spherical patch, common-average referenced smooth source fields and their spatial derivatives, two independently modulated leg signals with three harmonics each, and an individual six-angle atlas extending to harmonic four. The nuisance space includes common mode, ocular, movement, mu and beta activity. Noise is heteroscedastic. Contact transients and intermittent packet loss coexist. Eight regimes include loss of 48 electrodes at once. The 12 conditions in order are slow walking, fast impacts, acceleration, cap creep, high packet loss, prolonged contact faults, strong ocular activity, right attenuation, left attenuation, noisy electrodes, rapid translation and compound stress. All measurements use calibrated equivalent fields and synthetic gait waveforms.

The reference starts with robust simultaneous demixing and bilateral phase initialization. It estimates two phases, two excursions and two cap coordinates per frame with a nonlinear moving lead field. Robust weights alternate with a Schur complement for the eight unpenalized-in-time nuisance amplitudes. A banded fourth-difference penalty carries information through missing sensor banks. The graph inverse uses repeated evaluation with a temporal preconditioner, then reconciles harmonic phase branches and evaluates the kinematic atlas. No latent labels or fixture identifiers are available to either numerical method.

A first unwrapped single-leg initialization lost cycles on bursts. A bilateral carrier removed those errors. A locally smoothed robust baseline nearly passed the initial, milder design. Acquisition-bank failures and a higher-order joint reference were added before freezing. The strongest control now explicitly interpolates low-coverage intervals. No conclusions about a particular frontier model follow from these mechanical controls alone.

## Validation protocol

Build with the sole dev tag from environment/. From this private directory run `./verify dev 1`, `./verify dev 2`, `./verify fresh 1`, `./verify fresh 2`, then `./verify NAME 1` for each control. The run wrapper uses disposable ARM64 containers, no network, two CPUs, 3 GiB with no additional swap, CPU PyTorch and single-thread numerical libraries. The CPU path was selected under the explicit fast-CPU exception to the seed's GPU recommendation. All fixtures are generated in the verifier. The independent suite changes only the root SeedSequence in a temporary verifier copy. Elapsed seconds cover test.sh including interpreter startup. Memory is the cgroup peak in MiB across setup and verification. Raw records are in runs/. The physical component limits are simulator guardrails, independent of the five binding performance axes.

The first independent run already passed all five binding axes twice. Its maximum estimated coefficient was 1.3858, inside the former output guard but above the stated true source range. The final reference and strong control both restrict excursion to the specified 0.5–1.35. The separate instantaneous velocity guard was tightened from 730 to 700 degrees/s. The five quantitative ceiling pairs were unchanged. All controls and both suites were run again, plus two runs with a further independent seed withheld until after those changes. Use `./verify holdout 1` and `./verify holdout 2` to repeat that additional check. Earlier trial logs are retained under calibration/.

Final image build (from the task directory)

```bash
docker build -t bmebench-a-bme-138-ieeetnsre-eeg2gait-a-hierarchical:dev environment
```

Image ID during verification was sha256:9e684a64f9450eec9a328b83ba5ccf2da7899edd933e1bf6ca1fe565a0ad19eb. The wrappers use `docker run --rm` and read-only mounts for the test, solution and control directories.

The five pooled thresholds bind on all three suites. Worst-regime ceilings also keep 15–24% headroom on the dev and primary independent suites. On the extra holdout the worst field RMS and the instantaneous velocity guard have slightly more than 24% headroom. All five pooled margins there remain within target. We kept the frozen thresholds.
