# Round 1 engineering report

## Result and scope

The archived winner loses on reconstruction quality in all five regimes. It still passes the firmware probes and hard checks. The same entry point takes the same arguments. The changed measurement model removes the assumption that surviving samples are in the correct units and at the correct time. The oracle and controls run on the CPU-only ARM64 neuro-signal image with no model or data downloads.

The task uses the upstream 19-electrode cap, temporal and spectral patch embedding, temporal and anatomical convolution banks, cyclic regional mask, inter-window attention and projection. The starter matches the archived recorder byte for byte. See PROVENANCE.md for the verified source revision, extraction map and redistribution caveat. The signal phantom and fault model are benchmark extensions. This exercise makes no clinical performance claim.

## Why the reconstruction is coupled

The two circular buffers can start at different samples. Gain registers can persist or refresh independently. A common average constraint applies to all leads at the same physical instant. Copying the surviving archive literally can therefore force a large and incorrect common component into the gaps. The backup brings phase information but has an unknown scale per second, separate offsets in each feature, and sporadic gross errors. Calibrating it against a poor completion can absorb true neural activity into the inferred offsets.

The private reference ranks timing hypotheses with a cosine-domain Gaussian marginal and a log gain Jacobian. It evaluates close candidates with whole-cap firmware in temporal context. A Schur complement then couples continuous gain changes to source innovations and sensor contrasts under common average referencing. The robust packet fit profiles the affine nuisance parameters while differentiating through the repaired instrument. The final result respects the measured trace subspace, amplitude bounds and instantaneous reference. These inference choices stay private.

W targets missing waveforms. V charges for damaging synchronized surviving traces. D targets high-frequency detail and S targets 8–30 Hz amplitude even when phase is ambiguous. B penalizes spatial errors on longitudinal contrasts. Z checks the clean nonlinear representation. Pursuing a packet fit without accounting for impulses or offsets can distort the trace and the bipolar montage. Excessive regularization suppresses band activity and changes the derivative energy. The six pooled ceilings are each tighter than the corresponding average of the five regime ceilings.

## Verification

The previous B report was read before editing. The hidden verifier retains the independent firmware path and reference derivative probes, monitors calls on the actual module identities, and now checks the common pointer and bounded scale of every surviving trace. It independently recomputes telemetry. Every hard failure is fatal to reward. For each regime a partial sum divided by its full sample count is a lower bound because errors are nonnegative. Early termination only occurs when the regime cannot pass or a result is missing. Other regimes still run. Incomplete sets receive no pooled credit. Logs distinguish lower bounds from measured full means.

Each independent Docker job ran the installer, interface smoke and full test entry point. Containers used the assigned tag, automatic removal, two CPU quota, four thread variables set to two, 4 GiB memory, and disabled networking. The verifier pins one compute thread, monitors 3072 MiB peak worker RSS and has a 1480 second inner deadline inside the 1500 second task limit. The larger time budget accommodates 30 scored calls, replay and two boundary cases. The ordinary shared Python worker trust model applies. These checks do not constitute process isolation against malicious code.

| Candidate | Reward | Checks passed | Failed regimes | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|
| dev | 1.0 | 55/55 | 0/5 | 299.58 | 652.8 |
| validation | 1.0 | 55/55 | 0/5 | 295.18 | 653.5 |
| r0_winner | 0.0 | 24/30 | 5/5 | 273.95 | 627.7 |
| strong_competent_baseline | 0.0 | 38/44 | 5/5 | 194.45 | 656.1 |
| decoupled_or_static | 0.0 | 25/31 | 5/5 | 9.34 | 647.6 |
| standalone_bypass | 0.0 | 21/55 | 0/5 | 269.17 | 670.1 |
| nop | 0.0 | 6/30 | 5/5 | 3.43 | 609.1 |

The slowest oracle used 299.58 s. The inner deadline is 4.94× that runtime. Both full suites passed the replay test at relative tolerance 0.00001. A separate interleaved replay of the first recording from each cohort showed bitwise equality of waveform and telemetry (repeat.log). All 30 development metric vectors matched earlier independent executions exactly. The standalone control reproduced all the quality measurements but failed the identity hooks.

## Controls

- r0_winner uses the successful file-writing commands from the archived trajectory. See a-controls/r0_winner/README.md and proof.txt. Docker replay from the starter produces the installed modules byte for byte.
- strong_competent_baseline uses the same timing inference, full-record conditioned source model, robust affine packet profiling and nonlinear optimization. It commits to the initial marginal acquisition gains before fitting missing activity. V exposes that decision.
- decoupled_or_static uses timing evidence and a joint Gaussian gain/source estimate. It emits telemetry without nonlinear refinement of the waveform.
- standalone_bypass uses the complete oracle on a fresh equivalent instrument. This isolates actual instance use.
- nop leaves the shipped workspace untouched.

| Regime | Winner V, first record | Winner V lower bound | V ceiling | Strong failed axes | Decoupled failed axes |
|---|---:|---:|---:|---|---|
| posterior_alpha | 0.67424 | 0.06742 | 0.01750 | V | Z |
| bilateral_burst | 1.05299 | 0.21060 | 0.02550 | V | Z |
| staggered_spindles | 0.61592 | 0.12318 | 0.02220 | V | Z |
| migrating_multiband | 0.92929 | 0.18586 | 0.01800 | V | Z |
| chain_surge | 0.95528 | 0.19106 | 0.01980 | V | Z |

## Calibration and holdout

Initial development used cohort 167827. A preliminary check on 90611431 exposed instability in posterior alpha V and Z at five replicates. Those checks are calibration evidence only. The final design uses ten posterior-alpha replicates and five in each other regime, with equal regime weights. The final validation cohort 582021973 was run after freezing the revised contract. It changes source and sensor innovations, pointer trajectories, gain trajectories, packet drift, noise, and impulses while retaining nominal calibration and gap layouts. The limits describe these phantom families. Arbitrary new geometries or arbitrary seeds carry no guarantee.

Each cell shows the error followed by the percentage margin, computed as 100 times one minus error divided by its limit. Decisions use full precision.

### Dev

| Scope | W | V | D | S | B | Z |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 0.27545 (18.263%) | 0.01620 (20.200%) | 0.52535 (18.043%) | 0.13927 (18.554%) | 0.30572 (18.256%) | 0.02406 (18.712%) |
| posterior_alpha | 0.23372 (21.041%) | 0.01335 (23.735%) | 0.47697 (20.505%) | 0.10761 (20.872%) | 0.25491 (21.081%) | 0.01930 (22.482%) |
| bilateral_burst | 0.32844 (20.282%) | 0.02038 (20.088%) | 0.53398 (20.301%) | 0.18256 (20.625%) | 0.35888 (20.425%) | 0.03664 (20.338%) |
| staggered_spindles | 0.26006 (20.470%) | 0.01752 (21.089%) | 0.60465 (20.231%) | 0.13567 (21.119%) | 0.29039 (20.223%) | 0.02324 (20.132%) |
| migrating_multiband | 0.25070 (20.413%) | 0.01429 (20.637%) | 0.46279 (20.483%) | 0.12046 (20.748%) | 0.26903 (20.641%) | 0.01839 (21.421%) |
| chain_surge | 0.30434 (20.744%) | 0.01547 (21.872%) | 0.54834 (20.988%) | 0.15005 (21.440%) | 0.35540 (20.135%) | 0.02273 (21.073%) |

### Validation

| Scope | W | V | D | S | B | Z |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 0.27637 (17.991%) | 0.01674 (17.515%) | 0.52491 (18.110%) | 0.14025 (17.984%) | 0.30468 (18.533%) | 0.02466 (16.705%) |
| posterior_alpha | 0.23651 (20.098%) | 0.01396 (20.254%) | 0.48391 (19.349%) | 0.10980 (19.265%) | 0.25574 (20.823%) | 0.01959 (21.333%) |
| bilateral_burst | 0.33150 (19.539%) | 0.02090 (18.022%) | 0.53136 (20.693%) | 0.17778 (22.704%) | 0.36241 (19.643%) | 0.03885 (15.538%) |
| staggered_spindles | 0.25810 (21.070%) | 0.01808 (18.573%) | 0.60520 (20.159%) | 0.13711 (20.285%) | 0.28388 (22.011%) | 0.02415 (17.007%) |
| migrating_multiband | 0.24925 (20.874%) | 0.01498 (16.801%) | 0.46083 (20.819%) | 0.12249 (19.413%) | 0.26879 (20.710%) | 0.01880 (19.678%) |
| chain_surge | 0.30650 (20.182%) | 0.01581 (20.153%) | 0.54328 (21.718%) | 0.15406 (19.341%) | 0.35260 (20.765%) | 0.02189 (23.996%) |

## Reproduction and review

The final evidence is in r1/final. Each job includes results.json, run.log and reward.txt. See its README.md for replay instructions. The independent audit compares all six axes against NumPy, checks off-grid pointer and scale rejection and checks every threshold at equality and just above. Hash manifests cover both task files and control sources. PUBLIC-HANDOFF.md lists the six public files. The only public check is an interface smoke. Earlier B and C reports belong to the archived version. Role B should start from the refreshed public set.
