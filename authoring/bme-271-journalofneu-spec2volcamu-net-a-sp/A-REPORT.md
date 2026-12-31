# Role A engineering report

## Decision and scope

The offline CPU variant uses a reduced, analytically weighted encoder and tissue-gated scan. The upstream model supplies the three parallel convolution paths, pointwise SiLU fusion, temporal attention and the four-way spatial sequence transformation. See PROVENANCE.md for the pinned lineages and departures from the trained system. No training, patient records, downloads, CUDA device or full-resolution replication is involved. The seed's GPU preference was waived under the CPU clause based on the measured verification cost.

The fixed instrument transforms true regional spectrograms into calibration and query targets, and separately transforms submitted estimates into predicted volumes. Each query has a 20-second spectral history ending six seconds before acquisition. Atlas projection and the scan generate six overlapping regional maps on a 6 × 16 × 16 slab. Each hidden subject contributes 48 paired calibration epochs and 96 unlabeled queries. All 120 subjects together score 11,520 single volumes per suite.

A private comparison in linkage.py loads the original forward definitions from the two read-only source files. With the unused channels set to zero in the original wider branches, the trimmed encoder gave zero maximum absolute difference. The directional scan with the CPU recurrence also matched exactly. The convolutional residual, attention residual and recurrent contribution had RMS 0.3520, 0.7147 and 2.7185 respectively on seeded test inputs. The comparison covers the adapted blocks, not the learned end-to-end model.

The verifier authenticates instrument.py and checks model.py's syntax after replacing only the two hook bodies with pass. The parent executes the cascade with two array-only worker interfaces. It alone makes the features, regional basis and final images. The second worker sees responses rather than raw scalp data. This enforces the integration path for ordinary implementations, without claiming process security against malicious submissions. Contract checks cover zero-based indexing, half-open clock and frequency bins, slice order and spacing, NaN semantics, convolution and scan boundaries, evidence availability, local statistics, zero padding, cut points and aggregation. As no ranks or peak picking determine grades, equality at a ceiling passes.

## Reference

The front end estimates broadband corruption with spectral differences. It iteratively imputes missing observations, registers spectral templates against the empirical signal subspace and uses residual covariance to estimate the full interference patterns. Weighted joint estimation and spectral cross-moments refine the sources. The final smoother incorporates marginal frame precision. In calibration, the spatial fit includes a nuisance intercept. Leave-one-out errors flag corrupted scans across regions. Robust regional fits average plausible response profiles over timing, dispersion and undershoot.

An early pilot had 13.34% structural margin on seed 1234448782. This motivated frame-dependent uncertainty and joint scan rejection. That first stress seed then gave 0.01726007 pooled structural loss. Seed 2999011003 confirmed stable pooled errors but gave worst-case structure and active margins of 12.14% and 12.63%. After that pilot only these two per-regime ceilings changed, from 0.0272 and 0.150 to 0.0283 and 0.155. This leaves 15.56% and 15.45% on that pilot. Both pilot scores and the old controls are retained separately. The final independent seed 2207899196 was drawn after refinement. The same generator and limits apply to both suites. Only the seed differs. Seeds and all scores remain private.

## Verification

Build with `docker build -t bmebench-a-bme-271-journalofneu-spec2volcamu-net-a-sp:dev environment` from the task directory. From this directory use `./run.sh reference dev` or `./run.sh reference fresh`. Replace reference with a control name for controls. Each disposable container has two CPUs, a 3 GiB memory limit with no extra swap, all four requested thread variables, no network, and read-only input mounts. The verifier lowers thread counts internally. The image uses the specified ARM64 base. The task manifest validates with Harbor 0.28.0. A direct Docker check also ran the one public smoke with the reference.

| Run | Seed | Reward | Workload seconds | Docker seconds | 600 s ratio | Peak GiB | SHA-256 of activity, coefficients and images |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev1 | 50819 | 1.0 | 45.455 | 50.650 | 11.85× | 0.906 | 867be08341e96912fa984aaa2bfdf79cb423f2d41033f9f893a4a332f37460db |
| dev2 | 50819 | 1.0 | 52.848 | 58.392 | 10.28× | 0.907 | 867be08341e96912fa984aaa2bfdf79cb423f2d41033f9f893a4a332f37460db |
| fresh1 | 2207899196 | 1.0 | 43.170 | 48.187 | 12.45× | 0.906 | cee536af7d0c8b5b85294b2412220c9b1cbdb109788771e579abc7f3680aa888 |
| fresh2 | 2207899196 | 1.0 | 40.178 | 44.371 | 13.52× | 0.907 | cee536af7d0c8b5b85294b2412220c9b1cbdb109788771e579abc7f3680aa888 |

Workload time starts at entry to verification after imports. Docker time spans the entire run, including the reference installation, Python startup and cleanup. Ratios use Docker time. Peak memory comes from the container cgroup. Two consecutive runs per seed have identical output bytes.

## Margins

All five errors are minimized. Headroom is 100 × (limit − measured) / limit. The worst lock uses the maximum of the twelve regime means separately on each axis.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| mean | Source | 0.25 | 0.200699654 | 19.72% | 0.200914718 | 19.63% |
| mean | Volume | 0.192 | 0.154338771 | 19.62% | 0.155482731 | 19.02% |
| mean | Structure | 0.0205 | 0.016117601 | 21.38% | 0.016152559 | 21.21% |
| mean | Active | 0.126 | 0.101498260 | 19.45% | 0.103348248 | 17.98% |
| mean | Quiet | 0.081 | 0.064824238 | 19.97% | 0.065332852 | 19.34% |
| peak | Source | 0.294 | 0.237621428 | 19.18% | 0.235719636 | 19.82% |
| peak | Volume | 0.23 | 0.185591656 | 19.31% | 0.182061502 | 20.84% |
| peak | Structure | 0.0283 | 0.021780706 | 23.04% | 0.020885921 | 26.20% |
| peak | Active | 0.155 | 0.119772540 | 22.73% | 0.117927099 | 23.92% |
| peak | Quiet | 0.095 | 0.077097098 | 18.85% | 0.073680168 | 22.44% |

| Discrete invariant | Both suites | Allowance |
| --- | --- | --- |
| Correct floating types, shapes and finite outputs | Pass | 0 violations |
| Activity in [−2,2] and coefficients in [−4,4] | Pass | 0 violations |
| Off-mask output exactly zero | Pass | 0 violations |
| Unchanged instrument and cascade outside hooks | Pass | 0 violations |
| Failed regime ceilings | 0 | 0 |

## Mechanical controls

| Control | Reward | Source | Volume | Structure | Active | Quiet | Failed regimes | ≥2 misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | — | — | — | — | — | interface | interface |
| standalone_bypass | 0.0 | — | — | — | — | — | interface | interface |
| decoupled_or_static | 0.0 | 1.16391177 | 1.07157127 | 0.24683649 | 0.55898364 | 0.47944927 | 12 | 12 |
| strong_competent_baseline | 0.0 | 0.31238155 | 0.26304571 | 0.04111955 | 0.18552100 | 0.09810585 | 10 | 6 |

The starter and standalone volume predictor reach the unimplemented encoder. The bypass supplies a direct dual ridge predictor outside the required path. The static implementation inverts the centered nominal dictionary and applies one fixed delay kernel. The strong control detects lead faults, removes broadband gain, estimates coherent residual modes with iterative imputation, fits joint electrode-level Huber IRLS with noise weighting, smooths temporally, regresses spatial modes with an intercept and tunes robust smooth kernel fits using approximate leave-one-out errors. None use ground truth. Full-precision measurements, including the worst error for each control, are in runs/.

## Regime audit

Each cell gives errors in the order source, volume, structure, active, quiet. Misses refer to the per-regime limits alone.

| Index | Stress | Dev | Fresh | Strong | Strong misses |
| --- | --- | --- | --- | --- | --- |
| 0 | Mixed drift | 0.18362209, 0.14088080, 0.01282361, 0.08921643, 0.05881773 | 0.18327361, 0.13848664, 0.01308967, 0.09221857, 0.06107217 | 0.23605002, 0.18314787, 0.02059978, 0.11664845, 0.08296632 | none |
| 1 | Spectral displacement | 0.16180567, 0.12109941, 0.01014402, 0.07843237, 0.05277326 | 0.16488663, 0.12531977, 0.01083418, 0.08556222, 0.05216740 | 0.44323590, 0.41588686, 0.08353844, 0.32021562, 0.11209943 | Source, Volume, Structure, Active, Quiet |
| 2 | Dense coherent pickup | 0.19285405, 0.15085196, 0.01371724, 0.10158800, 0.05863400 | 0.19170978, 0.14918925, 0.01530081, 0.10009116, 0.06421374 | 0.29664517, 0.23279307, 0.03066302, 0.15249256, 0.09263363 | Source, Volume, Structure |
| 3 | Electrode loss | 0.20894157, 0.16292780, 0.01807461, 0.11174272, 0.06967132 | 0.20748956, 0.16537744, 0.01679513, 0.10634351, 0.06492429 | 0.25996424, 0.20961460, 0.02804050, 0.14370079, 0.08729674 | none |
| 4 | Transient bursts | 0.19794086, 0.15208583, 0.01617054, 0.10102607, 0.06351031 | 0.19009387, 0.14600698, 0.01465739, 0.09593703, 0.06367470 | 0.26138560, 0.20996008, 0.02871476, 0.13971586, 0.08968516 | Structure |
| 5 | Heteroscedastic noise | 0.23762143, 0.18312126, 0.02178071, 0.11977254, 0.07709710 | 0.22306557, 0.17549320, 0.02088592, 0.11792710, 0.07334570 | 0.30539705, 0.25649133, 0.03921615, 0.16812013, 0.10321659 | Source, Volume, Structure, Active, Quiet |
| 6 | Late response and bad pairs | 0.19437927, 0.14454501, 0.01401434, 0.09042923, 0.06029907 | 0.20532539, 0.16170538, 0.01604425, 0.10148075, 0.06427175 | 0.40161451, 0.36547453, 0.06488743, 0.27510817, 0.11117887 | Source, Volume, Structure, Active, Quiet |
| 7 | Early response and bad pairs | 0.19492626, 0.15423143, 0.01631637, 0.10019214, 0.06789585 | 0.20479670, 0.16410028, 0.01805708, 0.11215282, 0.06661132 | 0.25237930, 0.21009690, 0.02831395, 0.14078976, 0.09008814 | Structure |
| 8 | Broad overlapping bands | 0.20118752, 0.15149824, 0.01762675, 0.10624015, 0.06914241 | 0.19690921, 0.15125067, 0.01755844, 0.11048093, 0.06971481 | 0.26520213, 0.20407940, 0.02952368, 0.14380897, 0.08985590 | Structure |
| 9 | Shift and dropout | 0.19264058, 0.14235598, 0.01438285, 0.09165823, 0.06083204 | 0.19304256, 0.14300565, 0.01333043, 0.08945793, 0.06179577 | 0.36445591, 0.30867117, 0.05267856, 0.24080754, 0.10579428 | Source, Volume, Structure, Active, Quiet |
| 10 | High transient pickup | 0.21338508, 0.16287587, 0.01867092, 0.10794391, 0.06871004 | 0.21466410, 0.16379602, 0.01770740, 0.11154180, 0.07368017 | 0.27575737, 0.22231014, 0.03233644, 0.15435302, 0.09058697 | Structure |
| 11 | Combined stress | 0.22909147, 0.18559166, 0.01968926, 0.11973733, 0.07050772 | 0.23571964, 0.18206150, 0.01957000, 0.11698515, 0.06852240 | 0.38649142, 0.33802258, 0.05492191, 0.23049114, 0.12186817 | Source, Volume, Structure, Active, Quiet |

All reported controls ran on the development suite. This measures separation against the specified numerical controls. No frontier-model trial has been run.

## Reading the margins

All five pooled axes have 17.98–21.38% margin over the two suites. All five development worst-case guards and four out of five fresh worst-case guards are also in the 15–24% target band. Fresh worst-case structure has 26.20% margin, above the preferred band and below the 28% outer limit. Its pooled margin is 21.21%. The earlier stress pilot reached a structural error of 0.02389725 against the same final 0.0283 guard. Tightening this guard to accommodate the easier fresh realization would remove the requested 15% protection for that pilot. The solver and limits were held fixed after drawing the final seed.

A separate numerical check recomputed the five errors including explicit zero-padded 3-D windows on a perturbed phantom. They agreed with the grader. See check_metric.py and runs/metric-smoke. The test inputs are transformed spectral contrasts. Transfer to measured EEG or clinical volumes is outside this benchmark.
