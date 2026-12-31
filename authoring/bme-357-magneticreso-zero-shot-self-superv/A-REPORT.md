# Round 0 engineering report

## Scope

The task reconstructs accelerated 3D fluid-sensitive MRI after readout separation. The subject is a small volume with a branching lumen, thin side ducts, fluid reservoirs, spatial phase and heterogeneous background. The scanner has five complex receiver channels, four shots, partial Fourier coverage and an irregular sampling lattice. Each regime has two eight-plane acquisitions. The 12 parameter sets in tests/scans.py change coverage, interleaving, direction and scale of excursions, noise, array localization, object phase, through-plane slope, branch width, signal loss and branching. The physical input is undersampled multi-coil k-space. No truth, patient scan or pretrained network is submitted to a solver function.

Only recon/data/transforms.py and recon/models/resnet.py are editable. The verifier installs a clean package and checks the other numerical sources against its manifest. Its subprocess sees one masked acquisition per call. The parent uses the original split sampler, centered transforms, sensitivity expansion and reduction, batched differentiable normal-equation solver and relative complex loss. A solver that writes an independent image cannot replace the reported image. The process separation limits inadvertent leakage. It does not provide an adversarial security sandbox against a root agent.

The first extension recovers common shot motion and phase. The second supplies three frozen image estimates to the scan-specific regularizer. Two fitting partitions, one validation partition and a final full acquisition are cached independently. The fitted channel weights and positive consistency penalty are selected by validation. This is a reduced trainable stage with real backpropagation through CG. See PROVENANCE.md for deviations from the full research network. The model approximates motion by coil-image phase ramps and uses an exact simulated reference, so the limits are engineering criteria without clinical validation.

## Evidence

The private audit in lab/audit.py verified disjoint masks and complete coverage on all 48 acquisitions. A numerical probe comparing the original torch forward operator with the independent SciPy implementation had relative error 1.48e-7. The adjoint inner product error was 1.42e-8. Regimes 1, 6 and 9 each executed 14 stage calls. Selected penalties changed from 0.18268 to 0.41133, 0.48624 and 0.29056 respectively. The selected first channel weights were 0.13233, 0.10054 and 0.17561, versus an initial 1/3. Both starter and solved interface smokes passed. Raw output is in logs/audit.

The oracle eliminates unknown image coefficients in a noise-regularized coil covariance objective. It fits bounded ramps by frequency continuation, with additional starts for suspect solutions. A single initial scale had failed on regime 6 during development. The spatial prior alternates low-order phase estimation and accelerated positive synthesis with a subvoxel point spread function. A local support estimate varies shrinkage against a smoother tissue component. Different iteration depths give the trainable stage a choice between detail, noise and aliasing. No phantom geometry or test answers are encoded in the solution.

## Reproduction and resource use

Run ./build and ./check oracle dev dev1 from this private directory. Repeat with dev2 as log name. Use ./check oracle 42197 fresh1 and repeat with fresh2. The stress check changes the seed and test directory only. Development uses 1357 and 1358. Independent stress uses 42197 and 42198 after calibration. Earlier diagnostic logs dev0, study1 and tune are intermediate experiments, excluded from this report. The final transcripts for each pair match exactly across all regime and aggregate metric values.

The authorized ARM64 imaging base runs offline without a GPU request. The image tag is bmebench-a-bme-357-magneticreso-zero-shot-self-superv:dev. Docker used two CPUs, a 3 GiB memory and swap ceiling and all four thread variables set to two. Numerical workers use one thread to avoid oversubscription. Times include setup inside the container and are rounded to whole seconds. Peak bytes are from the container cgroup. The 600 s timeout is a safety limit and timing is never scored.

| Run | Reward | Seconds | Peak bytes | Timeout factor |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 44 | 863535104 | 13.6× |
| dev2 | 1.0 | 36 | 863154176 | 16.7× |
| fresh1 | 1.0 | 49 | 862154752 | 12.2× |
| fresh2 | 1.0 | 46 | 862425088 | 13.0× |
| nop | 0.0 | 25 | 800239616 | 24.0× |
| standalone_bypass | 0.0 | 27 | 800464896 | 22.2× |
| decoupled_or_static | 0.0 | 39 | 810885120 | 15.4× |
| strong_competent_baseline | 0.0 | 55 | 860581888 | 10.9× |

## Oracle margins

Every axis is an upper limit. Margin equals 100 × (limit − observed) / limit. Each regime mean has the same weight. The second lock tests the largest regime mean for each axis.

| Lock | Axis | Limit | Development | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Complex | 0.111 | 0.09007318 | 18.85% | 0.08750660 | 21.17% |
| Pooled | Readout | 0.390 | 0.31415179 | 19.45% | 0.31184578 | 20.04% |
| Pooled | Projection | 0.036 | 0.02762622 | 23.26% | 0.02763907 | 23.22% |
| Pooled | Deficit | 0.059 | 0.04793195 | 18.76% | 0.04622752 | 21.65% |
| Pooled | Residual | 1.040 | 0.83662068 | 19.56% | 0.83636082 | 19.58% |
| Worst | Complex | 0.132 | 0.10421725 | 21.05% | 0.10537180 | 20.17% |
| Worst | Readout | 0.449 | 0.35345797 | 21.28% | 0.34382925 | 23.42% |
| Worst | Projection | 0.041 | 0.03189017 | 22.22% | 0.03345725 | 18.40% |
| Worst | Deficit | 0.074 | 0.06055259 | 18.17% | 0.06027526 | 18.55% |
| Worst | Residual | 1.100 | 0.88220175 | 19.80% | 0.89507511 | 18.63% |

Each run passed all 96 feature-pair checks including exact zero anchor, finite arrays, displacement and phase bounds, plus all 24 complex volume checks including the peak magnitude ceiling of 1.6. These are hard validity gates, with no partial credit.

## Controls

Each control ran through the same tests/test.sh in a fresh container. Reproduce with ./check NAME dev NAME. The untouched workspace supplies an adjoint estimate. The standalone control installs and exercises an independent iterative SENSE CLI without changing the two modules. Its output is ignored by design. The static control supplies three regularized 24-step CG solutions without shot adjustment. The strong control shares the full oracle alignment algorithm, uses complex isotropic 3D TV with 90 accelerated iterations, six dual updates per iteration, a soft phase constraint, noise-scaled continuation and three candidate strengths. It participates in the same learned fitting and consistency steps. The per-regime count below requires at least two simultaneous worst-lock violations.

| Control | Complex | Readout | Projection | Deficit | Residual | Pooled failures | ≥2 failures by regime | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.6063680 | 0.8489675 | 0.0865999 | 0.4291969 | 6.9393131 | 5/5 | 12/12 | 0.0 |
| standalone_bypass | 0.6063680 | 0.8489675 | 0.0865999 | 0.4291969 | 6.9393131 | 5/5 | 12/12 | 0.0 |
| decoupled_or_static | 0.6411244 | 0.8784291 | 0.1164711 | 0.4226125 | 6.0932392 | 5/5 | 12/12 | 0.0 |
| strong_competent_baseline | 0.1507669 | 0.4154712 | 0.0144335 | 0.1057943 | 0.8731343 | 3/5 | 11/12 | 0.0 |

### Strong numerical control by regime

| Regime | Complex | Readout | Projection | Deficit | Residual | Worst-lock failures |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0.1398510 | 0.3692641 | 0.0127703 | 0.0987620 | 0.8807408 | Complex, Deficit |
| 2 | 0.1437717 | 0.4174604 | 0.0101606 | 0.1009298 | 0.8740540 | Complex, Deficit |
| 3 | 0.1481459 | 0.4408549 | 0.0127409 | 0.1026927 | 0.8485095 | Complex, Deficit |
| 4 | 0.1361605 | 0.3732716 | 0.0128155 | 0.0928377 | 0.8737963 | Complex, Deficit |
| 5 | 0.1672044 | 0.4478102 | 0.0229701 | 0.1181887 | 0.8790299 | Complex, Deficit |
| 6 | 0.1543166 | 0.4225694 | 0.0156632 | 0.1084063 | 0.8311308 | Complex, Deficit |
| 7 | 0.1593576 | 0.3969498 | 0.0126468 | 0.1131253 | 0.8889708 | Complex, Deficit |
| 8 | 0.1505772 | 0.4724858 | 0.0133442 | 0.1029391 | 0.8493321 | Complex, Readout, Deficit |
| 9 | 0.1864949 | 0.4489005 | 0.0178104 | 0.1352720 | 0.9813807 | Complex, Deficit |
| 10 | 0.1301605 | 0.3997882 | 0.0120469 | 0.0899290 | 0.8627353 | Deficit |
| 11 | 0.1321413 | 0.3386423 | 0.0159498 | 0.0917782 | 0.8572177 | Complex, Deficit |
| 12 | 0.1610218 | 0.4576569 | 0.0142836 | 0.1146710 | 0.8507135 | Complex, Readout, Deficit |

Unrounded values appear in the individual logs. The controls measure discrimination against these implementations. No frontier agent trial was performed. The anonymity review and public digests are in PUBLIC-HANDOFF.md. Keep the complete original MIT notices with this internal distribution.
