# Round 0 independent verification

**needs_a_repair**. The independent strong control scored 1.0 on the frozen blind suite. It passed 12 specimens and the pooled check. Three of four wrong controls failed. This blocks promotion under the specified rule. The discrepancy is workload-dependent and does not establish an engine defect.

## Public review and design

All 22 public digests matched the handoff. Public source and paths showed no identifying paper, person, host, mirror or repository references. The Dockerfile inherits the approved physics-robotics ARM64 base with uid 0. The fixed engine uses the upstream three-dimensional affine transfer, grid, arc, strand and rigid momentum code. No blocking contradiction was found. The contract sets no numerical sensor severity range. The fixed driver owns parsing, so malformed submissions and outputs are rejected without imposing behavior on out-of-contract malformed experiments.

The prior tests were moved unopened to preblind-tests. Independent targets and workloads were generated before oracle access. The private generator and solver are in b-controls. The solver eliminates shared nodal velocities by a low-rank inverse and solves for 12 final rigid degrees of freedom. It advances each particle's memory after evaluating the stress. Fixed seeds 741923 through 741934 give two specimens each for balanced inertia, long relaxation, short relaxation, overlapping loads, light needle and light thread. The last four probe contact parameters near box edges. Calibration includes swept frequencies, distinct clock offsets, missing intervals, affine drift, load-biased compression, pickup, shared marker motion and vector outliers. Transfer changes the span orientation and excitation. Equal specimen weighting and mandatory individual and pooled limits follow the published contract.

The 16-file manifest in b-controls/frozen.sha256 pins the grader and data. A fresh static build checks fixed host digests and collects three regular sources. A separate observer reconstructs both twists using double precision and checks each contact during fitting and replay. The host enforces interior and determinant checks. Fresh unprivileged chroot runs have only the static binary, a 768 MiB address limit, 2 MiB stream limits and a 30 s timeout. Compilation has 160 s and a 2800 MiB per-process limit. Manual Docker runs were capped at 3 GiB, with network disabled and no GPU. Native Harbor used the supplied 4096 MiB environment setting. The reported limits are enforcement settings, not measured peaks.

## Native Harbor 0.28.0

| Agent | Trial suffix | Reward | Pass | Fail | Verifier seconds | Exceptions |
|---|---|---:|---:|---:|---:|---:|
| oracle | RQmiv3H | 1.0 | 13 | 0 | 13.678439 | 0 |
| nop | MF3habj | 0.0 | 0 | 13 | 3.125588 | 0 |

Harbor trial timestamps include verifier setup. The 600 s timeout exceeds four times 13.678439 s. Oracle midpoint output matched every component exactly at driver precision. Returned-parameter replay determinants ranged from 0.9596647024 to 1.041229248. Continuous score margins below use 100 × (ceiling − score) / ceiling.

## Independent controls

| Control | Reward | Pass | Fail | Evidence |
|---|---:|---:|---:|---|
| nop | 0.0 | 0 | 13 | Contact check failed at midpoint |
| standalone bypass | 0.0 | 0 | 13 | Compiled replacement driver rejected by digest |
| static | 0.0 | 0 | 13 | Exact forward model and constant midpoint estimate |
| strong | 1.0 | 13 | 0 | No failed axes or regimes |

The pooled check counts as failed when scores are unavailable. The strong estimator searches both delays, profiles tool drift and registration with componentwise Huber IRLS, and uses damped box-constrained Gauss–Newton with finite differences through the full simulator. It receives only the record. No earlier winning round applies.

| Axis | Gate | Oracle | Strong | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|
| tissue | Mean | 0.002007845539268142 | 0.0033859959892092307 | 0.01405 | 85.71% |
| interface | Mean | 0.00030255889458060585 | 0.00047283723769000634 | 0.00205 | 85.24% |
| linear | Mean | 6.930473230941679e-05 | 0.00016109140173502055 | 0.000955 | 92.74% |
| moment | Mean | 0.00010509767214470933 | 0.00022758828066487158 | 0.00121 | 91.31% |
| marker | Mean | 0.000383362755561831 | 0.0006102082684893619 | 0.00271 | 85.85% |
| deformation | Mean | 0.0007872075754726017 | 0.0015358437450817472 | 0.0072 | 89.07% |
| tissue | Maximum | 0.007413365286626899 | 0.008391848400231503 | 0.0256 | 71.04% |
| interface | Maximum | 0.000577513329840538 | 0.001092858669278953 | 0.00575 | 89.96% |
| linear | Maximum | 0.00011628279303159785 | 0.00034629205563455295 | 0.0027 | 95.69% |
| moment | Maximum | 0.00018435479332765665 | 0.00035305468365108176 | 0.00378 | 95.12% |
| marker | Maximum | 0.000554491733565657 | 0.0011496166216763833 | 0.00685 | 91.91% |
| deformation | Maximum | 0.001351383669741745 | 0.003550149987910086 | 0.01375 | 90.17% |

## Reproduction and repair

From the repository root, run the following commands. The saved logs and JSON include all specimen results.

```bash
id=bme-124-iros-cressim-mpm-a-material-point
b=authoring/$id/b-controls
sha256sum -c "$b/frozen.sha256"
docker build --network none -t "bmebench-b-$id:verify" "tasks/$id/environment"
for c in nop bypass static strong; do bash "$b/run.sh" "$c"; done
python3 "$b/report.py"
docker rmi -f "bmebench-b-$id:verify" || true
```

For a diagnostic after freeze, the same strong sources were also compiled against the preserved Role A suite. They failed nine specimens and all six pooled axes, reward 0.0. The mean errors in table order were 0.02797627677, 0.005026234634, 0.002118201671, 0.002557762059, 0.004230485314 and 0.01262391052. See b-controls/comparison/log. Those results do not replace the blind run.

The blind generator chose marker sigma 0.00015 and 32 calibration markers. Role A used 0.00068–0.000986 and 24 markers, with different tool noise and load selection. Several variables changed together. Define a reproducible severity envelope for the next blind round, including absolute tool and marker sigma ranges, sensor coverage and load-conditioned corruption frequency. Preserve the physics and published scoring rules while independently regenerating within that envelope. Recheck both estimators on those fixtures. The current oracle margins of 71.04–95.69% leave ample room for stronger disturbances. No post-oracle tuning was applied to the frozen suite.
