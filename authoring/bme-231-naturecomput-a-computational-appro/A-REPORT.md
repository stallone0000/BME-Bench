# Role A engineering report · Round 2

## Scope and provenance

I reviewed the complete Round 1 B report before editing. Round 1 material remains in the easy pool, the earlier Role A handoff and reports are under round1, and the prior B and C reports still describe Round 1. This is a single offline T05_CSB cortical inversion and perturbation simulation on compbio-gpu ARM64 with two CPUs, no requested GPU and 4096 MiB. The two-file API and immutable 2660-byte prefix remain unchanged. The development grader derives from the previous independent isolation harness. Role B still needs to perform independent verification.

The local operator retains the upstream transfer functions and the 68-region structural matrices. The checked revision, methods, data extraction and distinction between upstream and synthetic mechanisms are recorded in PROVENANCE.md. The four-site calibration, drug kinetics and acquisition model are simulated experimental conditions. The task makes no clinical efficacy or safety claim.

## Structural changes

The 512-subject main batch comprises four distinct physiological regimes of 128 subjects. Every subject undergoes three 80 ms conditioning epochs followed by two 300 ms connected trials. Tracts are absent during calibration. A finite bath couples the regions even then. Pre-step inhibitory activity drives capture. Reversible binding, release and irreversible trapping change effective inhibitory decay inside the supplied conductance operator. A shared free inventory plus average site occupancy must equal cumulative dose. The cloned arms have separate baths and separate resource, adaptation and delayed-emission histories. The two conservation laws are enforced through full trajectory reconstruction. There is no intermediate optimizer or hidden internal state format to reproduce.

Simultaneously conditioned groups of four share boundary settings, drive, use and recovery. Their recording ports have unknown fixed wiring. Leakage is between ports, and drifting colored noise is added after detector mixing. The prior and the physical network use anatomical rows. Every unregistered bundle can fit local dynamics under multiple assignments, which can yield very different tract responses. The posterior must support both field recovery and stimulated versus sham propagation. The exact port mapping itself carries no score.

The first design used unrestricted random spatial loadings. A genuine single-pass registration followed by a joint fit passed it with 39/39. That invalidated the initial freeze. The preliminary result and superseded runs are under prelim2. The final acquisition uses regionally balanced spatial contrasts, with unit row norms and weak common loadings. This change removes the shortcut that extracted the spatial coefficients reliably from bundle averages. The public contract warns that rows may nearly cancel. The original single-pass control is retained, and the stronger baseline now iterates assignment and refitting 24 times. No loss cap was used to turn the preliminary pass into a failure.

## Numerical checks

* crosscheck2.log records the upstream comparison over 4096 states. Maximum component error was 7.11e-15. Both tract tables matched the archive exactly. Dense replay and independent sparse replay differed by at most 5.48e-13. Three million random updates preserved the synaptic simplex, site occupancy, monotone trapping and total ligand. All 12 physical mutations violated reconstruction on each of eight subjects, including shared arm baths, local baths during replay, omitted trapping, reversed bolus order and frozen occupancy.
* acquisition2.log records an independent dense observation projection. Recovering the injected detector noise from finite frames had maximum error below 1.62e-11. Simultaneous relabeling of parameters, inputs and both tract axes changed aligned trajectories by less than 1.36e-12.
* audit.py checks the contract ceilings against the verifier, strict pooled locks, public digests, anonymity across task files, entry points, metadata and kernel prefix. Smoke only checks shapes, dtypes and finiteness on a single four-region case.
* The oracle first fits the five fields locally with detector trends and robust residual weighting. It evaluates local sensitivities at the current shared bath, approximating their cross-region response during fitting only. It compares deterministic starting points for the anatomical registration and then carries the fitted assignment into a joint spatial update. Replay recomputes the complete shared inventories and all rates. The reference advances all pools directly, sums sparse delayed emissions and checks mass balance at every tick.
* The public binary score is the conjunction of 14 structural checks and 25 continuous ceilings. Each pooled cap is strictly below the mean of its four regime caps. Headroom is computed as `100 × (1 − loss / cap)`. Numerical identity, operator responsiveness, physical constraints and resource limits are separate gates.

## Controls and verification protocol

recover2.py extracts the final recorded source edits from the winning Harbor trial. The restored column.py and network.py have 16438 and 2122 bytes. Function locations agree with the trial. The archived replay scored 39/39 and all 25 unrounded losses were identical to the recorded verifier values. r1_reconnected retains that same estimator and replaces only the forward path. Its estimate digest must match r1_winner exactly. This tests the inverse independently of replay incompatibility.

The strong baseline handles all five fields, varying leakage, colored drift, contamination, missing data, the dynamic common bath and depletion. It initializes the spatial fit from bundle sums, iterates robust regression with exact four-site assignment, then solves the coupled spatial and nuisance system and performs exact replay. one_shot uses the initial assignment only. registered_two_stage uses the full multi-start registration and independent local fits with post-fit spatial shrinkage. decoupled_or_static assumes fixed port order while fitting the full continuous model. standalone_bypass uses a separate copy of the local update in both stages. bypass2.log confirms identical field and response arrays on eight audit subjects without operator instrumentation. nop leaves the stubs unchanged.

Full run logs and raw verifier JSON are in r2-logs. The private pilot was used for calibration only. Final validation changes all three seeds inside each temporary container. The dev and repeat main estimates and trajectories must have identical SHA-256 digests. The input evidence and threshold table are frozen in freeze2.sha256. The final run uses the same CPU, thread and memory limits for each control and every oracle run.

### Docker negative controls

Failures by regime count breached ceilings out of five. A dash indicates a worker contract failure before accuracy scoring. The final column lists pooled losses in the contract order of decay, adaptation, tonic, population and evoked.

| Control | Reward | Checks passed | Rest | Adaptation | Inhibition | Fast | Pool | Pooled losses |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| r1_winner | 0.0 | 10/39 | 5 | 5 | 5 | 5 | 5 | 2.0310, 2.1226, 2.0332, 2.8467, 2.6737 |
| r1_reconnected | 0.0 | 14/39 | 5 | 5 | 5 | 5 | 5 | 2.0310, 2.1226, 2.0332, 2.7225, 2.4065 |
| strong_competent_baseline | 0.0 | 14/39 | 5 | 5 | 5 | 5 | 5 | 1.0445, 1.0997, 1.0566, 1.4307, 1.4911 |
| one_shot | 0.0 | 14/39 | 5 | 5 | 5 | 5 | 5 | 1.8052, 1.8326, 1.8193, 2.3884, 2.2627 |
| registered_two_stage | 0.0 | 14/39 | 5 | 5 | 5 | 5 | 5 | 0.5124, 0.5809, 0.5245, 0.8214, 1.0638 |
| decoupled_or_static | 0.0 | 14/39 | 5 | 5 | 5 | 5 | 5 | 1.9867, 1.9881, 1.9980, 2.6148, 2.3816 |
| standalone_bypass | 0.0 | 4/39 | — | — | — | — | — | — |
| nop | 0.0 | 4/39 | — | — | — | — | — | — |

The unchanged Round 1 winner fails the new physical replay. With corrected replay, exactly the same estimated field tensor still fails all four regimes and the pool. The stronger registration baseline passed all 14 structural checks and breached all 25 continuous caps. The standalone implementation uses the local equations without calling the supplied operator and fails the required call checks. The starter raises NotImplementedError.

### Docker oracle runs

| Run | Checks passed | Reward | Verifier s | Main s | Identify s | Replay s | Combined peak RSS MiB | Margin range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 39/39 | 1.0 | 81.426 | 71.149 | 65.888 | 4.570 | 1552.6 | 18.15% to 19.67% |
| repeat | 39/39 | 1.0 | 86.207 | 78.191 | 72.957 | 4.663 | 1552.6 | 18.15% to 19.67% |
| fresh62901863 | 39/39 | 1.0 | 101.927 | 91.339 | 85.585 | 4.976 | 1552.8 | 17.39% to 22.74% |
| fresh31850947 | 39/39 | 1.0 | 83.429 | 73.339 | 68.010 | 4.606 | 1553.1 | 17.23% to 21.92% |

The slowest verifier retained 5.89× runtime headroom and the slowest main worker retained 5.91×. All measured loss margins lie between 17.23% and 22.74%. Dev and repeat matched byte-for-byte on the complete main estimates and both trajectories.

### Measured losses and margins

| Cohort and regime | Decay | Adaptation | Tonic | Population | Evoked |
|---|---:|---:|---:|---:|---:|
| dev · rest | 0.316212 (19.54%) | 0.350685 (19.57%) | 0.311829 (19.63%) | 0.607963 (19.58%) | 0.954254 (19.61%) |
| dev · adaptation | 0.301251 (19.67%) | 0.392797 (19.67%) | 0.296465 (19.66%) | 0.341777 (19.58%) | 0.482798 (19.53%) |
| dev · inhibitory | 0.341813 (19.57%) | 0.432296 (19.65%) | 0.354155 (19.51%) | 0.581147 (19.62%) | 0.795656 (19.63%) |
| dev · fast_excitation | 0.314358 (19.60%) | 0.361329 (19.53%) | 0.323535 (19.52%) | 0.537016 (19.61%) | 0.896837 (19.57%) |
| dev · pooled | 0.318409 (18.15%) | 0.384277 (18.24%) | 0.321496 (18.19%) | 0.516976 (18.20%) | 0.782386 (18.16%) |
| fresh62901863 · rest | 0.322059 (18.05%) | 0.357884 (17.92%) | 0.317681 (18.12%) | 0.621071 (17.85%) | 0.959000 (19.21%) |
| fresh62901863 · adaptation | 0.303631 (19.03%) | 0.377808 (22.74%) | 0.289716 (21.49%) | 0.336261 (20.88%) | 0.479148 (20.14%) |
| fresh62901863 · inhibitory | 0.339462 (20.13%) | 0.430757 (19.93%) | 0.357616 (18.72%) | 0.590213 (18.37%) | 0.787267 (20.48%) |
| fresh62901863 · fast_excitation | 0.308683 (21.05%) | 0.362466 (19.27%) | 0.317177 (21.10%) | 0.540860 (19.03%) | 0.891085 (20.08%) |
| fresh62901863 · pooled | 0.318459 (18.13%) | 0.382229 (18.67%) | 0.320548 (18.44%) | 0.522101 (17.39%) | 0.779125 (18.50%) |
| fresh31850947 · rest | 0.319920 (18.60%) | 0.356256 (18.29%) | 0.310830 (19.89%) | 0.618049 (18.25%) | 0.948923 (20.06%) |
| fresh31850947 · adaptation | 0.307099 (18.11%) | 0.390193 (20.21%) | 0.304610 (17.45%) | 0.344993 (18.83%) | 0.492994 (17.83%) |
| fresh31850947 · inhibitory | 0.338457 (20.36%) | 0.420091 (21.92%) | 0.360284 (18.12%) | 0.585600 (19.00%) | 0.773068 (21.91%) |
| fresh31850947 · fast_excitation | 0.305944 (21.75%) | 0.360550 (19.70%) | 0.325357 (19.07%) | 0.534023 (20.06%) | 0.872074 (21.79%) |
| fresh31850947 · pooled | 0.317855 (18.29%) | 0.381772 (18.77%) | 0.325270 (17.23%) | 0.520666 (17.62%) | 0.771765 (19.27%) |

### Reproduction and handoff

The image was built from the final environment using the tag bmebench-a-bme-231-naturecomput-a-computational-appro:r2. Historical archive replay uses archived2.sh. From this directory, run plan2.sh separately with verification, negative, old and bridge under Bash to reproduce the final suites. run2.sh uses named disposable containers, two CPUs, two threads per numeric library, 4096 MiB and no network. Each run copies the hidden suite into its own ephemeral filesystem. The host task and archived benchmark are unchanged by verification. Use summary2.py to verify the digests, archived trial equivalence, oracle margins, repeats, negative controls and runtime limits. The scripts and control implementations stay private. The solver-facing files are listed in PUBLIC-HANDOFF.md.

The reported margins cover the measured cohorts. Generalization to future independent generators and success rates of new frontier attempts remain unmeasured. The synthetic acquisition settings are part of the difficulty calibration. Changing spatial contrast, signal quality or coverage can change identifiability even when tensor shapes are preserved.
