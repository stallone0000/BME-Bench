# Role A engineering report

## Scope

The task extends a real sparse cone-beam reconstruction pipeline to paired contrast subtraction. The unknown is an increase in linear attenuation on a 20³ grid. Each post-contrast exposure contains shifted background plus enhancement, a changing quadratic response, planar drift, photon and read noise and unlabelled defects. The pre-contrast reference only describes the nominal background. Twelve protocols vary arc, magnification, flux, wobble, cluster burden, branch calibre, focal size and background including dense inserts. Each has 16 randomized anatomies and acquisitions. Sparse inputs use 6, 8 or 10 views. The grader independently renders 24 views of the recovered and true volumes.

The public software retains Geometry.project, grid sampling, EncoderV_mv.forward, wrapped vector quantization, cross-scale Model_mv.encode, forward_points and PointDecoder.forward. Fixed calibration replaces learned weights. The two edited modules operate on either side of this trunk. Every candidate supplies sparse projections to the trunk. The reference uses its point response to scale the volumetric sparsity penalty. Both dense reconstructions are independently passed through the same architecture by the grader. This is a deterministic inverse-problem extension of the reconstruction mechanism, with no attempt to reproduce clinical training or claim clinical validity.

The oracle constructs matched sparse projection and displacement matrices. It alternates integer initialization and asymmetric robust subpixel fitting of pose and response with accelerated constrained reconstruction. The field uses a latent positive distribution, finite-width partial-volume response, robust detector residuals and spatial regularization. A final recalibration and feature-dependent reweighting balance loss of thin branches against spill into background. Truth uses a separate direct accumulation implementation. Inputs and outputs cross the scoring process boundary as numerical arrays with pickle disabled. The verifier checks immutable module hashes and uses pristine prefixes in its own interpreter. This separation defends against incidental state changes and ordinary bypasses. Same-user code still shares the container.

## Operator checks

Private probe.py exercises a separate scan, compares sparse and direct projection, checks the shifted operator against its transpose and nulls the intermediate response to test its effect on the final output. It also calls the standalone method outside grading.

```text
[(6, 16, 16), (10, 10, 10)]
standalone callable (8, 28, 28) (20, 20, 20)
relative projector difference 4.84209390606618e-09
relative inner product difference 1.3809618944139337e-15
relative change in final volume on nulling fusion 0.06359185443755502
oracle same-case errors [0.11352634 0.16651059 0.25844151 0.05915341 0.05028415]
```

## Calibration and replication

Development and independent stress results use different random streams for all 192 scans. Only the root seed differs (39271 for dev, 74093138 for stress). In pilots, the high-variance maximum of 12 dense-response means gave 30.24% stress headroom even after increasing replication. Grouping dense response by exposure count ties this lock to the sparse-to-dense transfer objective while retaining all 12 local limits on each direct error. The final evaluation uses 16 scans per protocol. No fixtures or seeds enter the reference. A margin is 100 × (1 − error / ceiling). The second lock takes the maximum over all twelve protocol means on the first four axes. Dense feature error is additionally locked by sparse input view count, with four protocols (64 scans) per count. The per-protocol control failure counts conservatively exclude this fifth axis. Comparison uses unrounded values. Both runs on each suite earned 1.0 and produced identical metric matrices. The margin range applies to the measured suites. Independent draws may differ.

| Lock | Error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | Registered views | 0.1320 | 0.1069762 | 18.96% | 0.1102373 | 16.49% |
| pooled | Attenuation | 0.2100 | 0.1714184 | 18.37% | 0.1731022 | 17.57% |
| pooled | Boundary detail | 0.3400 | 0.2765151 | 18.67% | 0.2778542 | 18.28% |
| pooled | Spurious enhancement | 0.0780 | 0.0635684 | 18.50% | 0.0632064 | 18.97% |
| pooled | Dense feature error | 0.0660 | 0.0531266 | 19.51% | 0.0556844 | 15.63% |
| worst | Registered views | 0.1540 | 0.1238279 | 19.59% | 0.1261723 | 18.07% |
| worst | Attenuation | 0.2370 | 0.1904888 | 19.62% | 0.1959447 | 17.32% |
| worst | Boundary detail | 0.3690 | 0.2984983 | 19.11% | 0.2982527 | 19.17% |
| worst | Spurious enhancement | 0.0960 | 0.0760968 | 20.73% | 0.0808775 | 15.75% |
| worst | Dense feature error | 0.0715 | 0.0592692 | 17.11% | 0.0595244 | 16.75% |

The two discrete locks are complete execution with the protected code intact and valid, finite, bounded output for both stages on 192/192 scans. Both suites passed with zero violations. No slack applies to these gates.

## Controls

Each control ran through the same test.sh. Pooled numbers follow the metric order above. A dash means the candidate never produced both arrays. Complete per-protocol results and process outcomes are in evidence/.

| Submission | Reward | Pooled errors | Protocols failing at least two axes |
|---|---:|---|---:|
| nop | 0.0 | — | — |
| standalone_bypass | 0.0 | — | — |
| decoupled_or_static | 0.0 | 4.048072 / 2.824059 / 1.446653 / 2.710614 / 2.715572 | 12 |
| strong_competent_baseline | 0.0 | 0.144508 / 0.269687 / 0.432856 / 0.096696 / 0.110047 | 9 |

The untouched starter and the extra standalone solver leave the required calibration method unimplemented. Static subtraction fits gain and bias then combines quantile backprojection and the supplied response. The strong method uses the same cone geometry, matched transpose, robust subpixel nuisance fit and three alternating corrections as the oracle. It uses accelerated nonnegative sparse reconstruction with Huber TV, redescending residuals and a response-weighted final solve. The TV and sparsity strengths were tested at several settings. It reconstructs directly on the voxel lattice. No branch detects the grader. The experiments establish rejection of these controls, without a claim about untested agents.

| Protocol | Strong method errors | Failed local axes |
|---|---|---:|
| 1 | 0.168327 / 0.297913 / 0.451575 / 0.096585 / 0.139793 | 4 |
| 2 | 0.135377 / 0.235283 / 0.396367 / 0.089659 / 0.100121 | 1 |
| 3 | 0.160677 / 0.300683 / 0.459863 / 0.111543 / 0.120077 | 4 |
| 4 | 0.139794 / 0.286792 / 0.450825 / 0.096303 / 0.117339 | 3 |
| 5 | 0.154526 / 0.273655 / 0.426074 / 0.083552 / 0.117217 | 3 |
| 6 | 0.124191 / 0.235140 / 0.418729 / 0.095046 / 0.083380 | 1 |
| 7 | 0.141076 / 0.257318 / 0.420362 / 0.088758 / 0.112058 | 2 |
| 8 | 0.134348 / 0.275952 / 0.449734 / 0.099444 / 0.101883 | 3 |
| 9 | 0.130324 / 0.235294 / 0.385693 / 0.084513 / 0.093942 | 1 |
| 10 | 0.147980 / 0.314385 / 0.476370 / 0.109469 / 0.133726 | 3 |
| 11 | 0.151227 / 0.267830 / 0.442121 / 0.109282 / 0.098945 | 3 |
| 12 | 0.146250 / 0.256003 / 0.416556 / 0.096196 / 0.102081 | 3 |

| Views | Dev dense | Stress dense | Static dense | Strong dense |
|---|---:|---:|---:|---:|
| 6 | 0.0592692 | 0.0577064 | 2.7724848 | 0.1257288 |
| 8 | 0.0520318 | 0.0595244 | 2.7626680 | 0.1045415 |
| 10 | 0.0480788 | 0.0498223 | 2.6115644 | 0.0998700 |

## Runtime proof

The supplied ARM64 imaging base runs these tensors and sparse operators efficiently on CPU. No GPU reservation, external weights, extra installs or network are needed. The private docker.sh uses the specified dev tag, --rm, network none, a 3 GiB memory and swap ceiling, two CPUs and all four two-thread variables. The verifier timeout is 600 s. Times include the complete test script. Peak is cgroup memory. GPU use is zero.

| Run | Seconds | Peak MiB | Timeout ratio |
|---|---:|---:|---:|
| dev1 | 74.977 | 743.00 | 8.00× |
| dev2 | 108.151 | 743.34 | 5.55× |
| stress1 | 100.394 | 742.11 | 5.98× |
| stress2 | 96.675 | 742.02 | 6.21× |
| nop | 9.318 | 686.26 | 64.39× |
| standalone_bypass | 7.038 | 687.11 | 85.25× |
| decoupled_or_static | 33.831 | 720.17 | 17.74× |
| strong_competent_baseline | 87.967 | 743.03 | 6.82× |

Rebuild with ./docker.sh build. Use ./check.sh oracle dev and ./check.sh oracle stress twice each, and ./check.sh NAME dev for each control directory name. The Harbor 0.28.0 task loader and public manifest were checked separately. The run evidence comes from direct container execution, without a hosted agent trial.
