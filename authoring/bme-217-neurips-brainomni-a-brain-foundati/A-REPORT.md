# Round 2 · Motion in mixed EEG and MEG telemetry

## What changed

One offline repair still consists of two instance methods. Both method signatures, the 16-source basis, the 64-channel attention calibration, the 512-sample recording, the four-stage byte alphabet and the optional byte budget remain compatible with the archived winning implementation. The two-second recordings run on two CPU cores. A single public zero fixture tests the interface. No development fixtures or seeds are public.

The magnetic lead field now depends on a hidden displacement every 62.5 ms. The generator differentiates the same softened dipole field used by the array, including the axial gradiometer subtraction and type referencing. The attached scalp sensors follow the head. Sensor memory crosses changes in displacement, range and reception. Two measured artifact traces overlap the source bands. Their unknown channel loadings change on the same unobserved boundaries as the field and reference gains. Abrupt changes in pickup, true neural activity, motion and high-variance faulty contacts all compete to explain the same observations. The contract supplies the local calibration and observation law. Only the private generator has access to latent realizations.

Every mandatory prefix is now consumed by a second receiver. It needs all four missing-lead differential traces for two seconds, while the archive needs the marked half second at full quality along with broadband field and spectral fidelity. Moving a mandatory bit to correct a fallback difference also changes full decoding. Optional bits compete across time and source for one hard byte budget. The inverse output separately faces the RMS over stacked nominal currents and withheld fields. These five errors each have a pooled comparison and four regime ceilings. A projected or re-normalized estimate cannot replace the independent receiver. This is a finite-rate, bounded CPU and memory task with offline access to each complete recording. There is no online causality claim.

## Grounding and scope

I checked the local upstream commit and the spatial, quantizer and loss modules listed in PROVENANCE.md. The public attention blocks, frozen device, RVQ, loss functions, runner and two MIT notices remain byte-identical to the archived task. ForwardSolution supplies L. The new inference runs inside BackWardSolution. The trusted verifier independently calls RVQ.decode twice and uses get_time_loss and the magnitude output of get_frequency_domain_loss. The operating conditions, synthetic movement model, monitor paths and engineering limits are benchmark extensions. The phantom does not establish performance on real patients.

The reference implementation estimates reference pickup and common change points from robust block spectra. It updates whitened source coefficients, head displacement, amplification and monitor pickup jointly with a masked delayed adjoint and sample-wise elimination of references. A mixture of noise scales changes contact weights between solves. The codec allocates prefix lengths globally and searches simultaneous spatial errors in two triangular systems, with phase updates and reranking for waveform and bipolar fidelity. Neither method has access to the generator, recording identity, truth or regime labels.

## Evidence and caveats

The archived source check links all five mutating commands in the trajectory to their executed shell strings. The two resulting installed file digests match the release Docker replay. The first archived recording also reproduced all five original metrics at logged precision. See a-controls/r1_winner/README.md and r2/witness.log. The old winner receives both new arrays and can ignore them. It passes the hard checks and fails numerically.

The strong control estimates switches, currents and nuisance contributions. It jointly solves for sources and both auxiliary signals, alternating with weighted calibration regressions, local movement updates and robust contact reweighting. It uses 14 inverse passes, ten coordinate sweeps over all admissible scalar levels with both receivers, spectral phase updates and global rate reallocations. The separate full evaluation in strong_all.json disables only conclusive early rejection. The static control is the earlier stationary inverse and packet optimizer. The standalone control delegates to a complete reference helper outside the submitted regions. Its local smoke test works, but the staged worker cannot import the extra file. The release traceback cuts off after 300 characters. A diagnostic repeat in detail_trace.json keeps the final 300 characters to verify the missing module directly. The nop uses both starters. The full-stream ablation uses the new inverse with the previous reference encoder.

An exploratory encoder diagnostic in r2/strongpilot.json gave the coordinate encoder the complete reference inverse. Its mean fallback error was 0.20949 and its full-field error was 0.19260 on the second calibration draw. It was competitive within the eventual telemetry ceilings. The task does not require a unique encoding method. That pilot used provisional limits and separate recovery metrics and is excluded from the release controls. The earlier alternating inverse pilot and initial winner replay are preserved as strong.json and winner.json.

Development uses master seed 7321702. The second calibration draw used 9321702. The initial validation draw 414504902 passed but had recovery slack of 14.51% for ocular and 24.19% for slip. I revised those two recovery ceilings and the corresponding two archive differential ceilings, then froze the task again. The preliminary draw belongs to calibration. The final validation suite changes only the two seed defaults after the new freeze. The two scripts in r2/check.sh and r2/witness.sh check the current and archived scoring paths. The former independently recomputes all five metrics, verifies all 25 public limits, calibration, packet bit order, coefficient support and rejection of nine invalid submissions. r2/reproduce.sh runs the release sequence. The results below are manual Docker runs on ARM64, with a 4 GiB container, no network, the exact two-CPU and four two-thread settings and automatic removal. The pre-existing B and C reports concern the earlier task.

The final winner replay passed the interface, all 16 hard checks in the first group, three boundary calls and both repeat probes. All five group ceilings failed. Its recovery error of 0.38739023 in that group gives an unavoidable pooled lower bound of 0.09684756 against 0.082. Early rejection therefore follows from the public scoring rule independently of runtime. The strong control failed recovery and marked playback in every group. Both its normal run and its run with early rejection disabled completed all 64 recordings with identical output hashes.

With the new inverse and only the old full-stream encoder, the first three groups satisfied the other four ceilings. Monitor MAE ranged from 0.36389 to 0.37075 versus the group cap of 0.271. The corresponding pooled lower bound alone exceeds 0.264. In the slip group the new encoder reduced monitor error from 0.36683 to 0.21391 while increasing archive field error from 0.15194 to 0.16942. This measures a real trade-off on the same recovered input.

## Release results

The post-freeze validation seed is 699676457. Its boundary seed is 699676554. For each split both runs produced identical SHA-256 hashes over Z and words for all 64 scored recordings. Pooled and regime means agree exactly. Each run also repeats a recording after the batch and in a new process.

| Oracle | Reward | Checks | Verifier s | Peak call s | Peak RSS MiB | Suite margin | Call margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 80/80 | 76.253 | 4.3973 | 590.99 | 7.87× | 6.82× |
| dev2 | 1.0 | 80/80 | 89.445 | 3.7455 | 589.95 | 6.71× | 8.01× |
| fresh1 | 1.0 | 80/80 | 57.44 | 4.5329 | 591.0 | 10.45× | 6.62× |
| fresh2 | 1.0 | 80/80 | 80.936 | 5.106 | 591.37 | 7.41× | 5.88× |

Each cell below gives the measured error and headroom as 100 × (1 − error / limit). Binding comparisons include every pooled limit and the smallest regime headroom on each axis for each split.

| Split and group | Stacked RMS | Field MAE | Spectrum MAE | Archive differential | Monitor differential |
|---|---:|---:|---:|---:|---:|
| dev1 pooled | 0.067095 (18.18%) | 0.170110 (19.00%) | 0.096065 (18.59%) | 0.062844 (17.31%) | 0.216348 (18.05%) |
| dev1 slip | 0.061765 (21.32%) | 0.169420 (20.83%) | 0.095955 (20.70%) | 0.062238 (20.21%) | 0.213909 (21.07%) |
| dev1 ocular | 0.069812 (18.35%) | 0.167440 (21.76%) | 0.094044 (22.28%) | 0.061417 (21.26%) | 0.213122 (21.36%) |
| dev1 burst | 0.069520 (20.09%) | 0.171112 (20.04%) | 0.096679 (20.10%) | 0.063991 (20.01%) | 0.220276 (18.72%) |
| dev1 memory | 0.067281 (20.85%) | 0.172467 (19.41%) | 0.097583 (19.35%) | 0.063731 (20.34%) | 0.218086 (19.53%) |
| fresh1 pooled | 0.066511 (18.89%) | 0.170469 (18.82%) | 0.096313 (18.38%) | 0.061925 (18.52%) | 0.212931 (19.34%) |
| fresh1 slip | 0.063707 (18.84%) | 0.167668 (21.65%) | 0.096186 (20.51%) | 0.058722 (24.72%) | 0.209979 (22.52%) |
| fresh1 ocular | 0.064771 (24.24%) | 0.172289 (19.49%) | 0.096211 (20.49%) | 0.059500 (23.72%) | 0.215585 (20.45%) |
| fresh1 burst | 0.069305 (20.34%) | 0.170895 (20.14%) | 0.097141 (19.72%) | 0.066396 (17.00%) | 0.217011 (19.92%) |
| fresh1 memory | 0.068261 (19.69%) | 0.171024 (20.08%) | 0.095715 (20.90%) | 0.063084 (21.15%) | 0.209150 (22.82%) |

Binding headroom spans 17.005% to 20.011%. The largest individual headroom is 24.716%.

| Control | Reward | Failed / completed groups | Stacked RMS | Field | Spectrum | Archive | Monitor | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r1_winner | 0.0 | 1/1 | ≥0.096848 | ≥0.075048 | ≥0.032240 | ≥0.071101 | ≥0.113750 | 158.396 |
| strong_competent_baseline | 0.0 | 4/4 | 0.107143 | 0.200817 | 0.112655 | 0.089657 | 0.217618 | 95.555 |
| decoupled_or_static | 0.0 | 1/1 | ≥0.120355 | ≥0.093464 | ≥0.034348 | ≥0.099333 | ≥0.126289 | 30.758 |
| standalone_bypass | 0.0 | 0/0 | — | — | — | — | — | 9.997 |
| nop | 0.0 | 1/1 | ≥0.263445 | ≥0.582315 | ≥0.119902 | ≥0.473362 | ≥0.472322 | 14.109 |
| full_stream_only | 0.0 | 3/3 | ≥0.050274 | ≥0.113802 | ≥0.063514 | ≥0.045304 | ≥0.275366 | 55.428 |
| strong_all | 0.0 | 4/4 | 0.107143 | 0.200817 | 0.112655 | 0.089657 | 0.217618 | 89.701 |

The ≥ entries are lower bounds from complete groups with zero assumed for every unmeasured group. A dash indicates that the standalone helper failed staging. The strong_all row is an expanded evaluation of the same implementation.

| Strong control | Stacked RMS | Field | Spectrum | Archive | Monitor |
|---|---:|---:|---:|---:|---:|
| slip | 0.094401 | 0.198593 | 0.110569 | 0.083010 | 0.208653 |
| ocular | 0.096285 | 0.195387 | 0.110602 | 0.080624 | 0.215125 |
| burst | 0.123831 | 0.204285 | 0.114942 | 0.101104 | 0.225700 |
| memory | 0.114056 | 0.205002 | 0.114508 | 0.093888 | 0.220992 |

The public handoff contains digests of the 11 public files. The frozen manifest covers those plus the solution and verifier. No host identifier, private path, individual username, paper identifier, repository link or mirror URL matched the release audit. The original institutional rights notices remain in LICENSE.
