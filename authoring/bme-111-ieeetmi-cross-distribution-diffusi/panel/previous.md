# Paired CT repair verification

## Findings and repair

The 18-check paired examination from Role B is the release target. The 19-check Role C receipt predates this protocol. Raw logarithmic readout contains the ratio of accumulated panel flux to current incident fluence. Treating it as a line integral biased initialization when a high-fluence exposure preceded a low-fluence one. Later robust weighting and support selection could preserve the error.

The new baseline initialization removes the estimated reservoir contributions in pulse order and solves the positive spectral transmission quadratic. It initially imputes open-beam flux at invalid channels, then uses the first fitted image to update those channels. Both linear fits use the adapted shifted CG solver. The unknown channel bias starts at zero. Joint fitting then updates material, drift and bias through the complete nonlinear readout and its transpose. Regularization couples adjacent sections and penalizes changes relative to the committed baseline. This is a single algorithm for every acquisition.

The fixed controller still invokes guidance, velocity-to-score conversion and patch aggregation after all 96 updates. The next stage sees this output. The final image enters both scoring and persistence replay. The worker uses local prior evaluations for the terminal correction. See PROVENANCE.md for the exact upstream mapping. This is a CPU phantom test with a small locally trained model. It establishes no clinical performance.

## Counterexample and frozen test

The unchanged Role B verifier and the repaired solution passed 18/18 in pulse/original. All scans and all numerical error formulas remain unchanged in the release. Several original margins exceeded 28%. Only stricter or identical bounds were adopted, published in the contract and applied in grade.py. The original checksums are in b-controls/recheck/frozen.sha256 and the original test copy is in pulse/frozen.

| Seed 811736 | Before | After | Original maximum | Release maximum |
|---|---:|---:|---:|---:|
| attenuation | 0.002046297141 | 0.0007549972096 | 0.00109 | 0.00102 |
| temporal | 0.001398021788 | 0.0002172116863 | 0.000347 | 0.000295 |
| section | 0.002802295906 | 0.000563946856 | 0.0008 | 0.00075 |
| calibration | 0.01048157642 | 0.001376914554 | 0.001795 | 0.001655 |
| projection | 0.005695959926 | 0.005220604964 | 0.0088 | 0.0088 |

| Pooled error | Before | After | Original ceiling | Release ceiling |
|---|---:|---:|---:|---:|
| attenuation | 0.0008674942604 | 0.0007607679252 | 0.001 | 0.00096 |
| temporal | 0.0003135569982 | 0.0002152391275 | 0.00031 | 0.00027 |
| section | 0.0007167283413 | 0.0005329969991 | 0.000729 | 0.00067 |
| calibration | 0.001895949312 | 0.00114194638 | 0.00141 | 0.00141 |
| projection | 0.005736514108 | 0.00569770562 | 0.00814 | 0.00715 |

At baseline stage 1 on this examination the channel RMSE dropped from 0.435 to 0.0646. At the baseline commitment it was 0.000671. The offline check in pulse/physics.log also tested the full response, adjoint and inverse on all 24 rotations. With known missing flux and zero bias the largest noiseless inverse discrepancy was 4.27e−14 or less. Neither truth nor these diagnostic inputs enter solve.sh.

## Headroom and repeatability

Margins are 100 × (1 − error / ceiling). Each maximum is the largest over the four regime maxima. The generator uses 12 consecutive seeds per suite. Development starts at 811732. The first independent draw starts at 843444617, after the solver was fixed and before tightening ceilings. The additional blind draw starts at 272277590, after freezing the full release. Only the generator seed changes. All comparisons use full precision.

| Suite | Axis | Mean | Mean margin | Maximum | Maximum margin |
|---|---|---:|---:|---:|---:|
| dev | attenuation | 0.0007607679252 | 20.753% | 0.0008114941247 | 20.442% |
| dev | temporal | 0.0002152391275 | 20.282% | 0.0002308687802 | 21.739% |
| dev | section | 0.0005329969991 | 20.448% | 0.0005786066016 | 22.852% |
| dev | calibration | 0.00114194638 | 19.011% | 0.001376914554 | 16.803% |
| dev | projection | 0.00569770562 | 20.312% | 0.006802525834 | 22.699% |
| fresh | attenuation | 0.0007587542208 | 20.963% | 0.0008076628204 | 20.817% |
| fresh | temporal | 0.0002131377862 | 21.060% | 0.0002317985881 | 21.424% |
| fresh | section | 0.0005242864886 | 21.748% | 0.0005964781857 | 20.470% |
| fresh | calibration | 0.00110943394 | 21.317% | 0.001260135282 | 23.859% |
| fresh | projection | 0.005725537921 | 19.923% | 0.007158958112 | 18.648% |
| blind | attenuation | 0.0007845818087 | 18.273% | 0.0008540834218 | 16.266% |
| blind | temporal | 0.0002101982767 | 22.149% | 0.0002303160529 | 21.927% |
| blind | section | 0.0005277029011 | 21.238% | 0.0005788262347 | 22.823% |
| blind | calibration | 0.001192081056 | 15.455% | 0.001392730994 | 15.847% |
| blind | projection | 0.005953134813 | 16.739% | 0.006932506778 | 21.222% |

The first fresh suite meets the 18%–24% target on all ten gates. The additional blind suite remains above the 15% required floor. Its narrowest margin is pooled calibration. The maximum attenuation, maximum calibration and pooled projection margins there also fall below 18%. Both independent suites sample the same phantom family. They do not establish these bounds for every admissible anatomy or acquisition.

## Controls

Private sources under a-controls/pulse reproduce the untouched starter and the three negative implementations from b-controls/recheck. Standalone returns a constant masked field and zero operators. Static uses normalized backprojection with fixed encoder readings. The strong control fits latent tissue, shifts and channel offsets jointly with bounded L-BFGS-B, causal two-reservoir filtering and its adjoint, spectral physics, robust weights, spatial and section TV, a temporal penalty and prior feedback. It uses up to 380, 450, 530 and 650 iterations. The controller independently applies the prior even to a bypass submission.

| Control | Reward | Checks passed | Failed exams | Failed regimes | Failed pooled axes |
|---|---:|---:|---:|---:|---|
| nop | 0.0 | 1/18 | 12/12 | 4/4 | attenuation, temporal, section, calibration, projection |
| standalone_bypass | 0.0 | 1/18 | 12/12 | 4/4 | attenuation, temporal, section, calibration, projection |
| decoupled_or_static | 0.0 | 1/18 | 12/12 | 4/4 | attenuation, temporal, section, calibration, projection |
| strong_competent_baseline | 0.0 | 2/18 | 12/12 | 4/4 | attenuation, temporal, section, calibration |

| Strong control | Mean | Maximum | Exam failures |
|---|---:|---:|---:|
| attenuation | 0.002499534044 | 0.00312799319 | 12/12 |
| temporal | 0.0007287343186 | 0.001034741578 | 12/12 |
| section | 0.002066571738 | 0.002758857624 | 12/12 |
| calibration | 0.007841361747 | 0.01013262063 | 12/12 |
| projection | 0.006890347908 | 0.008327050868 | 0/12 |

## Execution

Native Harbor 0.28.0 job native-1798582251, trial bme-111-ieeetmi-cross-distributi__RJRqEuq, returned 1.0 without an exception. All 17 non-resource records matched the offline release run. In each pair of offline runs the 12 acquisition records including probes and all five mean records matched exactly. All oracle probes passed at every stage. Each of 24 epochs returned four sets of finite bounded outputs with exact mask support and encoder locks.

| Run | Passed | Seconds | Sampled RSS bytes | Largest probe error |
|---|---:|---:|---:|---:|
| dev1 | 18/18 | 69.52 | 1714388992 | 0 |
| dev2 | 18/18 | 78.81 | 1702682624 | 0 |
| fresh1 | 18/18 | 54.06 | 1714790400 | 0 |
| fresh2 | 18/18 | 78.57 | 1716477952 | 0 |
| blind1 | 18/18 | 82.72 | 1719123968 | 0 |
| blind2 | 18/18 | 70.91 | 1691295744 | 0 |
| native | 18/18 | 68.69 | 1716961280 | 0 |

The 600 s timeout is 7.25 times the slowest final oracle time. Offline Docker verification used the authorized ARM64 imaging base, UID 0, two CPUs, no network, no GPU and a 3 GiB memory cap with swap disabled. The adapter runs as UID 65534. The monitor samples RSS every 100 ms and can miss shorter peaks. The native allocation is 4096 MiB with the same internal sampled RSS guard.

The contract specifies pixel and bin origins, CSR precedence, zero detector extension, reflected response edges, pulse order and locks, cross-epoch state, fixed prior padding, stage and probe order, arithmetic reductions, inclusive ties and the full calibration formula. All 13 public files are hashed in PUBLIC-HANDOFF.md. The tree passed the binary-inclusive anonymity scan. The original 12 examinations, probe inputs, sampler and weights are unchanged.

## Reproduction

Build tasks/bme-111-ieeetmi-cross-distribution-diffusi/environment under the tag bmebench-a-bme-111-ieeetmi-cross-distribution-diffusi:dev. From this authoring directory run bash pulse/check.sh, bash pulse/run.sh dev1, bash pulse/run.sh fresh1 "$PWD/pulse/fresh" and bash pulse/run.sh blind1 "$PWD/pulse/blind". Repeat with suffix 2. For each listed control run subdir=final bash pulse/run.sh CONTROL. The initial unchanged verifier can be rerun with bash pulse/run.sh original "$PWD/pulse/frozen". The native command is in pulse/native.sh. Evidence is stored under pulse/ with the release digests in pulse/final.sha256.
