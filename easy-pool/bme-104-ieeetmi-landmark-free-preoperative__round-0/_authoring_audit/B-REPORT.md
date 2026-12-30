# Independent registration verification

**Ready for Role C.** The native oracle passed all 57 checks. All four required negative controls and the additional archived winner earned zero.

## Public boundary and independence

The ten public SHA-256 digests matched PUBLIC-HANDOFF.md. Inspection found no title, author, publication, repository, machine, user, internal path or mirror disclosure. The ARM64 imaging image inherits root. The contract explicitly requires CPU execution with two cores and no network, and task.toml reserves zero GPUs. The imaging stack name alone does not require GPU execution.

I set aside the pre-existing verifier unread and wrote the complete generator, worker, scoring code and launcher before accessing the solution. The pilot passed but left too little initial-pose and silhouette margin. I uniformly multiplied the nominal motion range by 0.79 and the range noise and drift by 0.80, keeping the explicit local-load extremes, seeds, all groups, thresholds and scoring unchanged. The final manifest is b-controls/freeze.sha256. I reran the controls and native jobs after freezing these files.

The upstream checkout contains the lifted camera geometry, confidence, weighted Procrustes, Euler rotation and hierarchical warping code identified in the grounding record. The synthetic boundary supplies descriptors and reduced response fields. The real adapter and tensor operators remain in the path. These phantom tests do not establish clinical safety.

## Hidden acquisitions and scoring

A seeded generator (387210 plus frame number) builds 36 distinct asymmetric closed meshes with 1000, 1319 or 1600 vertices. Each of the following groups has three equally weighted acquisitions.

| Group | Main stress |
|---|---|
| short-scale | 0.70 mm per relative unit |
| long-scale | 1.40 mm per relative unit and near-inverted roll |
| oblique | 47 degree nominal tilt |
| lateral-cut | 38 mm lateral displacement and clipping |
| tool | 38-pixel-wide diagonal obstruction |
| dropout | 42% independent dropout probability |
| spikes | Up to 20% corrupted ranges with errors up to 18 mm |
| decoys | 434 substituted descriptors out of 800 |
| local-load | Opposing local coefficients at both bounds |
| high-roll | 91 degree nominal roll |
| low-snr | Maximum descriptor noise and increased range noise |
| combined | Tilt, tool, lateral displacement, 24% dropout and 16% spikes |

The generator checks first-hit clean sample observability, residual dilation, range bounds and local geometry. The final audit found at least 327 jointly reliable samples, 10.7316 mm anchor distance and 0.0219067 normalized minimum singular value. It checked exact-truth scoring, edge counts, ray backprojection, 3D barycentric reconstruction and masks. Separate replay probes rejected NaN, invalid indices, insufficient support, excess scale and truncated output. See b-controls/audit_frames.log.

The launcher initializes a zero reward and fallback JSON before staging fresh regular Python sources. It verifies the three immutable files by digest. A UID 65534 worker gets read-only staged sources, temporary storage and only raw acquisitions. It runs engine.estimate with fresh instances, checks method calls and compares frame contents before and after calls. The parent regenerates truth and independently replays 1630 doubles per frame through the fixed operators. Candidate files in the workspace cannot substitute for these predictions. A timeout, invalid state, missing output or crash fails closed.

The CPU renderer clips triangle boxes to the sensor and resolves two-sided intersections by reciprocal-depth interpolation and nearest positive Z. Scoring uses the full clean image, including occluded areas, and the entire ordered mesh. Each frame must satisfy all six errors, edge ratios, depth, face normal and nonempty mask checks. Each group must meet all six mean limits. Six separate pooled checks and three operational checks bring the total to 57. Early failures count only checks reached. All checks are mandatory. Comparisons use unrounded float64 values.

## Native Harbor 0.28.0

The jobs under synth/b-verify-jobs use the task ID with -oracle and -nop suffixes. The verifier runs in the main container. Times come from the Harbor trial records.

| Agent | Reward | Exceptions | Verifier seconds | Worker seconds | Sampled worker-phase cgroup bytes |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 0 | 19.225105 | 14.806 | 523870208 |
| nop | 0.0 | 0 | 2.748728 | 1.179 | 388505600 |

The 600 s verifier allowance is 31.21 times the oracle verifier duration. The worker deadline is 480 s. Cgroup anonymous, shared and kernel memory are sampled every 40 ms during execution against 3 GiB, with a further check after replay. Brief spikes can escape sampling. The local oracle repeat matched every native case exactly. One submitted batch cannot prove determinism or independence against arbitrary malicious Python code.

## Discrimination

| Run | Pass | Fail | Total | Reward |
|---|---:|---:|---:|---:|
| oracle | 57 | 0 | 57 | 1.0 |
| nop | 1 | 1 | 2 | 0.0 |
| standalone-bypass | 0 | 1 | 1 | 0.0 |
| static | 4 | 53 | 57 | 0.0 |
| strong-competent-baseline | 21 | 36 | 57 | 0.0 |
| archived | 4 | 53 | 57 | 0.0 |

The starter raises during matching. The standalone NumPy estimator replaced the fixed adapter and failed integrity validation. The static estimator uses robust similarity alignment and zero deformation. The strong solver uses randomized quartet alignment, robust reweighting, candidate triangles incident on the three best descriptor vertices, nonnegative blend estimation and a bounded 29-variable joint fit with graduated Cauchy losses. It failed 11 of 12 acquisition families and four pooled metrics. The archived solver is byte-identical to prior.Yti9/b-controls/classical.py. It failed all 12 families. The private scripts are native.sh and trial.sh under b-controls, with individual JSON results for Docker controls.

## Quantitative margins

Headroom is 100 × (limit − oracle) / limit. Group and frame values are independent maxima for each solver. Errors are in mm for initial, material and visible, and percent for the remaining metrics.

| Scope | Error | Limit | Oracle | Headroom | Strong | Archived |
|---|---|---:|---:|---:|---:|---:|
| pooled | initial | 2.85 | 1.99146908 | 30.12% | 2.005451 | 2.15245354 |
| pooled | material | 0.083 | 0.034325147 | 58.64% | 0.0951244562 | 0.822163351 |
| pooled | visible | 0.05 | 0.0192102779 | 61.58% | 0.0677841074 | 0.459906681 |
| pooled | silhouette | 0.0034 | 0.0021253168 | 37.49% | 0.024019999 | 0.150872248 |
| pooled | strain | 0.074 | 0.046766628 | 36.80% | 0.092924699 | 0.621607991 |
| pooled | scale | 0.022 | 0.00654030411 | 70.27% | 0.0168653728 | 0.197654553 |
| group | initial | 3.85 | 3.0505951 | 20.76% | 3.09917405 | 3.27127889 |
| group | material | 0.13 | 0.0445541331 | 65.73% | 0.22025187 | 1.78286936 |
| group | visible | 0.11 | 0.0251442215 | 77.14% | 0.156955765 | 1.03194577 |
| group | silhouette | 0.009 | 0.0041300128 | 54.11% | 0.0605296251 | 0.283535185 |
| group | strain | 0.097 | 0.0542091265 | 44.11% | 0.148696754 | 1.05113819 |
| group | scale | 0.054 | 0.0113248231 | 79.03% | 0.0542239208 | 0.531010905 |
| frame | initial | 5.3 | 4.34313571 | 18.05% | 4.41595211 | 5.0879176 |
| frame | material | 0.22 | 0.0641167012 | 70.86% | 0.303858258 | 2.44194396 |
| frame | visible | 0.176 | 0.0409399713 | 76.74% | 0.247232853 | 1.48736739 |
| frame | silhouette | 0.0165 | 0.0123900384 | 24.91% | 0.0674897773 | 0.455963523 |
| frame | strain | 0.167 | 0.0661750032 | 60.37% | 0.153057808 | 1.16771092 |
| frame | scale | 0.087 | 0.0194734417 | 77.62% | 0.104523841 | 0.791339379 |
